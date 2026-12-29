// Passive read-only observer running in X's MAIN world.
// Reads only the public GraphQL timeline/profile responses X already fetches for
// the active tab to capture full post and X Article text without DOM truncation,
// and forwards minimal public post objects to SpamGram's isolated content script
// via window.postMessage.
// Never reads auth headers or cookies, never initiates network requests, and
// skips protected/locked accounts.
(() => {
  if (window.__spamgramHookInstalled) return;
  window.__spamgramHookInstalled = true;

  const GRAPHQL_OP = /\/graphql\/[^/]+\/([A-Za-z0-9_]+)\b/;
  const REPLIES_OPS = new Set(['UserRepliesTimeline', 'UserTweetsAndReplies']);
  const USER_POSTS_OPS = new Set([
    'UserTweets',
    'UserOriginalsTimeline',
    'UserArticlesTweets',
    'UserArticlesTimeline',
    'UserHighlightsTweets',
  ]);
  const SINGLE_TWEET_OPS = new Set(['TweetResultByRestId']);
  const TIMELINE_OPS = new Set([
    'HomeTimeline',
    'HomeLatestTimeline',
    'TweetDetail',
    'UserRepliesTimeline',
    'UserTweetsAndReplies',
    'UserTweets',
    'UserOriginalsTimeline',
    'UserArticlesTweets',
    'UserArticlesTimeline',
    'UserHighlightsTweets',
    'SearchTimeline',
  ]);
  const isWatchedOp = (op) => op === 'UserByScreenName' || TIMELINE_OPS.has(op) || SINGLE_TWEET_OPS.has(op);

  const usersByHandle = new Map(); // lowerHandle -> minimal display profile
  const usersById = new Map(); // rest_id -> minimal display profile

  const upgradeAvatarUrl = (url) => {
    if (!url || typeof url !== 'string') return null;
    return url.replace(/_normal(\.[a-zA-Z0-9]+)$/, '_400x400$1');
  };

  const formatBannerUrl = (url) => {
    if (!url || typeof url !== 'string') return null;
    const trimmed = url.replace(/\/+$/, '');
    return /\/\d+x\d+$/.test(trimmed) ? trimmed : `${trimmed}/600x200`;
  };

  const mergeProfile = (prev, next) => {
    const out = { ...(prev ?? {}) };
    for (const [k, v] of Object.entries(next ?? {})) {
      if (v !== null && v !== undefined && v !== '') out[k] = v;
      else if (!(k in out)) out[k] = v;
    }
    return out;
  };

  // Minimal display-only profile fields (stays strictly client-side for profile card UI).
  const extractUserObj = (u) => {
    if (!u || typeof u !== 'object') return null;
    if (u.__typename === 'UserUnavailable') return null;
    const legacy = u.legacy ?? {};
    const handle = u.core?.screen_name ?? legacy.screen_name ?? null;
    const id = u.rest_id ?? null;
    if (!handle && !id) return null;
    const rawAvatar = u.avatar?.image_url ?? legacy.profile_image_url_https ?? null;
    const rawBanner = u.banner?.image_url ?? legacy.profile_banner_url ?? u.profile_banner_url ?? null;
    const profile = {
      id,
      handle,
      name: u.core?.name ?? legacy.name ?? null,
      avatar: upgradeAvatarUrl(rawAvatar),
      banner: formatBannerUrl(rawBanner),
      blue: u.is_blue_verified ?? null,
      protected: !!(u.privacy?.protected ?? legacy.protected),
    };
    const merged = handle ? mergeProfile(usersByHandle.get(handle.toLowerCase()), profile) : profile;
    if (handle) usersByHandle.set(handle.toLowerCase(), merged);
    if (id) usersById.set(String(id), mergeProfile(usersById.get(String(id)), merged));
    return merged;
  };

  const user = (raw) => extractUserObj(raw?.core?.user_results?.result);

  const unwrap = (result) => {
    if (!result || typeof result !== 'object') return null;
    return result.tweet ?? result;
  };

  const extractArticle = (rawTweet) => {
    const art = rawTweet?.article?.article_results?.result ?? rawTweet?.article?.result ?? null;
    if (!art || typeof art !== 'object') return null;

    const title = typeof art.title === 'string' ? art.title.trim() : '';
    const articleId =
      art.rest_id != null && art.rest_id !== ''
        ? String(art.rest_id)
        : art.id != null && art.id !== ''
          ? String(art.id)
          : null;

    let body = '';
    let hasFullContent = false;
    const blocks = art.content_state?.blocks;
    if (Array.isArray(blocks) && blocks.length > 0) {
      const parts = [];
      for (const block of blocks) {
        if (!block || typeof block !== 'object') continue;
        const type = String(block.type || 'unstyled').toLowerCase();
        // Skip atomic blocks (inline images, embedded posts, media cards).
        if (type === 'atomic') continue;
        const txt = typeof block.text === 'string' ? block.text.trim() : '';
        if (!txt) continue;
        parts.push(txt);
      }
      if (parts.length > 0) {
        body = parts.join('\n\n');
        hasFullContent = true;
      }
    }
    if (!hasFullContent && typeof art.plain_text === 'string' && art.plain_text.trim()) {
      body = art.plain_text.trim();
      hasFullContent = true;
    }
    if (!hasFullContent && typeof art.preview_text === 'string' && art.preview_text.trim()) {
      body = art.preview_text.trim();
    }

    let combined = '';
    if (title && body) {
      combined = body.startsWith(title) ? body : `${title}\n\n${body}`;
    } else {
      combined = title || body;
    }
    if (!combined) return null;

    return {
      text: combined,
      is_article: true,
      is_article_preview: !hasFullContent,
      article_id: articleId,
      article_title: title || null,
    };
  };

  const fullText = (t) =>
    extractArticle(t)?.text ?? t?.note_tweet?.note_tweet_results?.result?.text ?? t?.legacy?.full_text ?? '';

  const normalizeRawTweet = (rawTweet) => {
    if (!rawTweet?.legacy) return null;

    const isRetweet = !!rawTweet.legacy.retweeted_status_result?.result;
    const authorProfile = user(rawTweet);
    if (!authorProfile?.handle) return null;
    // Skip protected/locked accounts completely so private posts are never scored.
    if (authorProfile.protected) return null;

    const legacy = rawTweet.legacy;
    const id = String(rawTweet.rest_id ?? legacy.id_str ?? '');
    if (!id) return null;

    const articleData = extractArticle(rawTweet);
    const text = articleData ? articleData.text : fullText(rawTweet);

    return {
      id,
      handle: authorProfile.handle,
      author: authorProfile,
      text,
      url: `https://x.com/${authorProfile.handle}/status/${id}`,
      created_at: legacy.created_at ? new Date(legacy.created_at).toISOString() : null,
      is_reply: !!(legacy.in_reply_to_status_id_str || legacy.in_reply_to_screen_name),
      is_retweet: isRetweet,
      is_article: !!articleData,
      is_article_preview: articleData ? !!articleData.is_article_preview : false,
      article_id: articleData?.article_id ?? null,
      article_title: articleData?.article_title ?? null,
      reply_to: legacy.in_reply_to_screen_name ?? null,
      reply_to_post: legacy.in_reply_to_status_id_str ?? null,
      parent_text: null,
      metadata_source: 'graphql',
    };
  };

  const normalizeAuthoredTweet = (item) => {
    const content = item?.itemContent ?? item;
    if (content?.promotedMetadata) return null;
    const rawTweet = unwrap(content?.tweet_results?.result);
    return normalizeRawTweet(rawTweet);
  };

  const extractInstructions = (op, body) => {
    const d = body?.data;
    if (!d) return [];
    if (op === 'HomeTimeline' || op === 'HomeLatestTimeline') {
      return d.home?.home_timeline_urt?.instructions ?? [];
    }
    if (op === 'TweetDetail') {
      return d.threaded_conversation_with_injections_v2?.instructions ?? [];
    }
    if (REPLIES_OPS.has(op) || USER_POSTS_OPS.has(op)) {
      return (
        d.user?.result?.timeline_v2?.timeline?.instructions ??
        d.user?.result?.timeline?.timeline?.instructions ??
        d.user_result_by_rest_id?.result?.timeline_response?.timeline?.instructions ??
        []
      );
    }
    if (op === 'SearchTimeline') {
      return d.search_by_raw_query?.search_timeline?.timeline?.instructions ?? [];
    }
    return [];
  };

  const linkModuleParents = (modTweets) => {
    const byId = new Map(modTweets.map((t) => [t.id, t]));
    for (let i = 0; i < modTweets.length; i++) {
      const t = modTweets[i];
      if (!t.is_reply) continue;
      const parent = (t.reply_to_post && byId.get(t.reply_to_post)) || (i > 0 ? modTweets[i - 1] : null);
      if (parent && parent.id !== t.id) {
        t.parent_text = parent.text;
      }
    }
  };

  const extractEntriesFromInstructions = (instructions) => {
    const allItems = [];
    for (const instruction of instructions ?? []) {
      const entries = [];
      if (Array.isArray(instruction.entries)) entries.push(...instruction.entries);
      if (instruction.entry) entries.push(instruction.entry);
      if (Array.isArray(instruction.moduleItems)) {
        const modTweets = [];
        for (const mi of instruction.moduleItems) {
          const t = normalizeAuthoredTweet(mi?.item);
          if (t) modTweets.push(t);
        }
        linkModuleParents(modTweets);
        allItems.push(...modTweets);
      }
      for (const entry of entries) {
        if (entry?.content?.itemContent) {
          const t = normalizeAuthoredTweet(entry.content);
          if (t) allItems.push(t);
        } else if (Array.isArray(entry?.content?.items)) {
          const modTweets = [];
          for (const sub of entry.content.items) {
            const t = normalizeAuthoredTweet(sub?.item);
            if (t) modTweets.push(t);
          }
          linkModuleParents(modTweets);
          allItems.push(...modTweets);
        }
      }
    }
    return allItems;
  };

  const sortNewestFirst = (tweets) =>
    [...tweets].sort((a, b) => {
      try {
        const diff = BigInt(b.id) - BigInt(a.id);
        return diff > 0n ? 1 : diff < 0n ? -1 : 0;
      } catch {
        return String(b.created_at ?? '').localeCompare(String(a.created_at ?? ''));
      }
    });

  const filterAuthoredForHandle = (tweets, targetHandle) => {
    const targetLower = String(targetHandle || '').toLowerCase();
    const byId = new Map();
    for (const t of tweets) {
      if (!t || t.is_retweet || t.author?.protected) continue;
      if (targetLower && String(t.handle || '').toLowerCase() !== targetLower) continue;
      const prev = byId.get(t.id);
      if (prev) {
        const prevFull = prev.is_article && !prev.is_article_preview;
        const nextPreview = !!t.is_article_preview;
        if ((prevFull && nextPreview) || String(t.text || '').length <= String(prev.text || '').length) {
          continue;
        }
      }
      byId.set(t.id, t);
    }
    return sortNewestFirst([...byId.values()]);
  };

  const parseOpFromUrl = (rawUrl) => {
    try {
      const u = new URL(String(rawUrl), location.origin);
      const m = GRAPHQL_OP.exec(u.pathname);
      if (!m) return null;
      return { op: m[1], variables: u.searchParams.get('variables') ?? null };
    } catch {
      return null;
    }
  };

  const parseGraphqlResponse = (meta, body) => {
    if (!meta || !body || typeof body !== 'object') return;
    const { op, variables } = meta;

    if (op === 'UserByScreenName') {
      const rawUser = body?.data?.user?.result;
      if (rawUser?.__typename === 'UserUnavailable') {
        const pm = /^\/([A-Za-z0-9_]{1,30})(?:\/|$)/.exec(location.pathname);
        window.postMessage(
          {
            spamgramUserUnavailable: {
              handle: pm?.[1] ?? null,
              reason: rawUser.reason ?? 'unavailable',
              message: rawUser.message ?? 'Account unavailable.',
            },
          },
          location.origin,
        );
        return;
      }
      const prof = extractUserObj(rawUser);
      if (prof?.handle) {
        window.postMessage({ spamgramUserProfile: prof }, location.origin);
      }
      return;
    }

    if (SINGLE_TWEET_OPS.has(op)) {
      const rawRes = body?.data?.tweetResult?.result ?? body?.data?.tweet_result?.result ?? null;
      const t = normalizeRawTweet(unwrap(rawRes));
      if (t && !t.is_retweet) {
        window.postMessage({ spamgramTweets: [t] }, location.origin);
      }
      return;
    }

    if (!TIMELINE_OPS.has(op)) return;
    const instructions = extractInstructions(op, body);
    const tweets = extractEntriesFromInstructions(instructions);

    const publicTweets = tweets.filter((t) => !t.is_retweet && !t.author?.protected);
    if (publicTweets.length) {
      window.postMessage({ spamgramTweets: publicTweets }, location.origin);
    }

    if (REPLIES_OPS.has(op) || USER_POSTS_OPS.has(op)) {
      let targetHandle = null;
      let targetProfile = null;
      try {
        const vars = variables ? JSON.parse(variables) : null;
        if (vars?.userId) {
          targetProfile = usersById.get(String(vars.userId)) ?? null;
          targetHandle = targetProfile?.handle ?? null;
        }
      } catch {
        // ignore
      }
      if (!targetHandle) {
        const pm = /^\/([A-Za-z0-9_]{1,30})(?:\/(with_replies|highlights|articles))?\/?$/i.exec(location.pathname);
        if (pm) targetHandle = pm[1];
      }
      if (!targetProfile && targetHandle) {
        targetProfile = usersByHandle.get(targetHandle.toLowerCase()) ?? null;
      }
      if (targetHandle && !targetProfile?.protected) {
        const authored = filterAuthoredForHandle(tweets, targetHandle);
        window.postMessage(
          {
            spamgramUserTimeline: {
              op,
              handle: targetHandle,
              profile: targetProfile,
              tweets: authored,
            },
          },
          location.origin,
        );
      }
    }
  };

  const safely = (fn) => {
    try {
      fn();
    } catch {
      // Ignore unexpected response shapes quietly.
    }
  };

  const prevOpen = XMLHttpRequest.prototype.open;
  XMLHttpRequest.prototype.open = function (method, url) {
    const meta = parseOpFromUrl(url);
    if (meta && isWatchedOp(meta.op)) {
      this.addEventListener('load', () =>
        safely(() => {
          const text = !this.responseType || this.responseType === 'text';
          const parsed = text ? JSON.parse(this.responseText) : this.response;
          parseGraphqlResponse(meta, parsed);
        }),
      );
    }
    return prevOpen.apply(this, arguments);
  };

  const prevFetch = window.fetch;
  window.fetch = function (input) {
    const url = typeof input === 'string' ? input : input?.url ?? '';
    const meta = parseOpFromUrl(url);
    const pending = prevFetch.apply(this, arguments);
    if (meta && isWatchedOp(meta.op)) {
      pending
        .then((response) => response.clone().json())
        .then((body) => safely(() => parseGraphqlResponse(meta, body)))
        .catch(() => {});
    }
    return pending;
  };
})();
