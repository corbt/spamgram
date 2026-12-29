// SpamGram AI Detector for X — passive-by-default content script.
// 1. Passively scores every visible tweet/reply long enough to score (>= 45 chars & >= 10 words)
//    via batched SpamGram calls, displaying a verdict icon on each scorable tweet.
// 2. Automatically augments X profile pages inline (right inside the profile header, above the
//    Posts/Replies tabs) with an aggregate AI score across all posts & replies seen from that
//    account in the session and on the profile — clicking opens an anchored details popover.
// 3. Clicking a post icon opens a floating report with an optional paid Pangram comparison.
(() => {
  const RESERVED_PATHS = new Set([
    'home', 'explore', 'notifications', 'messages', 'i', 'search', 'settings',
    'compose', 'jobs', 'lists', 'bookmarks', 'communities', 'premium', 'grok',
    'tos', 'privacy', 'login', 'signup', 'logout', 'intent', 'hashtag', 'share',
    'download', 'about', 'help', 'verified-choose',
  ]);
  const ARTICLE = 'article[data-testid="tweet"]';
  const TWEET_PILL_CLASS = 'sg-tweet-pill';
  const REPORT_ID = 'sg-tweet-report';
  const PROFILE_CARD_ID = 'sg-profile-card';
  const POPOVER_ID = 'sg-popover';

  // Client-side eligibility + high-confidence icon thresholds matching the SpamGram server.
  const MIN_SCORABLE_CHARS = 45;
  const MIN_SCORABLE_WORDS = 10;
  const HIGH_CONF_AI_MIN_ALIGNED = 0.015;
  const HIGH_CONF_HUMAN_MAX_ALIGNED = -0.35;
  const BATCH_DEBOUNCE_MS = 150;
  const MAX_BATCH_SIZE = 24;
  const MAX_CONCURRENT_BATCHES = 2;

  // Cohesive 17–18px icon family:
  //   - human:     Pangram green person + checkmark (high-confidence human)
  //   - bot:       Pangram orange robot head (high-confidence AI/bot)
  //   - uncertain: muted gray person + ? (borderline / maybe-AI)
  //   - too_short: faint gray circle-minus ⊖ (skipped, <10 words / <45 chars)
  //   - pending:   muted gray hourglass (queued / scoring in progress)
  //   - idle:      muted gray dashed ring ◌ (auto-score off — click to score)
  //   - error:     muted gray person + ! (server unreachable)
  const ICONS = {
    human:
      '<svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
      '<circle cx="9.5" cy="7.5" r="3.5"/>' +
      '<path d="M3 19.5c0-3.3 2.9-5.5 6.5-5.5 1.1 0 2.1.2 3 .6"/>' +
      '<path d="M15.2 17.8l2 2 4-4.2" stroke-width="2.3"/>' +
      '</svg>',
    bot:
      '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
      '<path d="M12 3.2v3.3"/>' +
      '<circle cx="12" cy="2.6" r="1.05" fill="currentColor" stroke="none"/>' +
      '<rect x="4.5" y="6.5" width="15" height="12.5" rx="3.5"/>' +
      '<circle cx="9.2" cy="12" r="1.25" fill="currentColor" stroke="none"/>' +
      '<circle cx="14.8" cy="12" r="1.25" fill="currentColor" stroke="none"/>' +
      '<path d="M9.5 15.6h5"/>' +
      '<path d="M2.5 12h2M19.5 12h2"/>' +
      '</svg>',
    mixed:
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">' +
      '<circle cx="12" cy="12" r="9"/><path fill="currentColor" stroke="none" d="M12 3a9 9 0 0 0 0 18Z"/></svg>',
    uncertain:
      '<svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
      '<circle cx="9.5" cy="7.5" r="3.5"/>' +
      '<path d="M3 19.5c0-3.3 2.9-5.5 6.5-5.5 1.1 0 2.1.2 3 .6"/>' +
      '<path d="M16.1 14.7a2 2 0 0 1 3.7 1c0 1.2-1.7 1.5-1.7 2.5"/>' +
      '<circle cx="18.1" cy="20.4" r=".9" fill="currentColor" stroke="none"/>' +
      '</svg>',
    too_short:
      '<svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
      '<circle cx="12" cy="12" r="8.2"/>' +
      '<path d="M8.5 12h7"/>' +
      '</svg>',
    pending:
      '<svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
      '<path d="M6.5 4h11"/>' +
      '<path d="M6.5 20h11"/>' +
      '<path d="M8 4v3.2a4 4 0 0 0 1.4 3L12 12l2.6-1.8a4 4 0 0 0 1.4-3V4"/>' +
      '<path d="M8 20v-3.2a4 4 0 0 1 1.4-3L12 12l2.6 1.8a4 4 0 0 1 1.4 3V20"/>' +
      '</svg>',
    idle:
      '<svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-dasharray="2.5 3.78" aria-hidden="true">' +
      '<circle cx="12" cy="12" r="8"/>' +
      '</svg>',
    error:
      '<svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
      '<circle cx="9.5" cy="7.5" r="3.5"/>' +
      '<path d="M3 19.5c0-3.3 2.9-5.5 6.5-5.5 1.1 0 2.1.2 3 .6"/>' +
      '<path d="M18.2 13.8v3.6" stroke-width="2.2"/>' +
      '<circle cx="18.2" cy="20.2" r=".95" fill="currentColor" stroke="none"/>' +
      '</svg>',
  };

  const esc = (s) =>
    String(s ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');

  const cleanHandle = (h) => String(h ?? '').replace(/^@/, '').trim();

  const cleanTweetText = (raw) =>
    String(raw ?? '')
      .replace(/\r\n?/g, '\n')
      .replace(/\n\n\n(@[A-Za-z0-9_]{1,30})/g, '\n\n$1')
      .replace(/(?<=[^\n])[ \t]*\n(@[A-Za-z0-9_]{1,30})(?=\s|$)/g, ' $1')
      .replace(/(@[A-Za-z0-9_]{1,30})\n[ \t]*(?=[^\n])/g, '$1 ')
      .replace(/^(?:@[A-Za-z0-9_]{1,30}[ \t]+)+/, '')
      .replace(/[ \t]*https?:\/\/t\.co\/[A-Za-z0-9]+/gi, '')
      .split('\n')
      .map((ln, i) => (i === 0 ? ln.trim() : ln.replace(/[ \t]+$/, '')))
      .join('\n')
      .replace(/\n{4,}/g, '\n\n\n')
      .replace(/[ \t]{3,}/g, '  ')
      .trim();

  const isEligibleText = (raw) => {
    const cleaned = cleanTweetText(raw);
    if (cleaned.length < MIN_SCORABLE_CHARS) return false;
    const words = cleaned.split(/\s+/).filter(Boolean);
    return words.length >= MIN_SCORABLE_WORDS;
  };

  const parseProfileRoute = (pathname = location.pathname) => {
    const m = /^\/([A-Za-z0-9_]{1,30})(?:\/(with_replies|highlights|articles|media|likes))?\/?$/i.exec(pathname);
    if (!m) return null;
    const handle = m[1];
    if (RESERVED_PATHS.has(handle.toLowerCase())) return null;
    return { handle, tab: (m[2] || 'posts').toLowerCase() };
  };

  const mergeProfile = (prev, next) => {
    const out = { ...(prev ?? {}) };
    for (const [k, v] of Object.entries(next ?? {})) {
      if (v !== null && v !== undefined && v !== '') out[k] = v;
      else if (!(k in out)) out[k] = v;
    }
    return out;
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

  // ---- Exact mirror of server.py:classify_tweet + summarize_scored_tweets ----

  const sigmoid = (x) => 1.0 / (1.0 + Math.exp(-Math.max(-60, Math.min(60, Number(x) || 0))));

  const calibratedTweetAiPct = (aligned) => Math.round(100 * sigmoid(11.0 * (Number(aligned) + 0.09)));

  const classifyTweetTier = (rec) => {
    if (!rec || !rec.scorable || rec.tweet_label === 'too_short' || rec.aligned_score == null) {
      return 'too_short';
    }
    const al = Number(rec.aligned_score);
    const predDef = Number(rec.pred_default) === 1;
    const predStrict = Number(rec.pred_strict) === 1;
    const predAlt = Number(rec.pred_alt) === 1;
    const predCaut = Number(rec.pred_caution) === 1;
    if ((predDef || al > 0) && (predStrict || al >= HIGH_CONF_AI_MIN_ALIGNED)) {
      return 'bot';
    }
    if (!predDef && !predAlt && !predCaut && al <= HIGH_CONF_HUMAN_MAX_ALIGNED) {
      return 'human';
    }
    return 'uncertain';
  };

  const summarizeScoredTweets = (scoredTweets, subsetLabel = 'all') => {
    const scorable = (scoredTweets || []).filter((t) => t && t.scorable && t.aligned_score != null);
    const scorableCount = scorable.length;
    const flagged = scorable.filter((t) => classifyTweetTier(t) === 'bot');
    const uncertain = scorable.filter((t) => classifyTweetTier(t) === 'uncertain');
    const human = scorable.filter((t) => classifyTweetTier(t) === 'human');

    const flaggedCount = flagged.length;
    const uncertainCount = uncertain.length;
    const likelyCount = uncertain.filter(
      (t) =>
        Number(t.pred_default) === 1 ||
        Number(t.pred_alt) === 1 ||
        (Number(t.pred_caution) === 1 && Number(t.token_count || 0) >= 25),
    ).length;
    const humanCount = human.length;
    const repliesCount = scorable.filter((t) => t.is_reply).length;
    const postsCount = scorableCount - repliesCount;

    if (scorableCount === 0) {
      return {
        subset: subsetLabel,
        verdict: 'Insufficient Text',
        verdict_level: 'insufficient',
        user_ai_score: null,
        flagged_count: 0,
        likely_ai_count: 0,
        uncertain_count: 0,
        human_count: 0,
        scorable_count: 0,
        total_count: 0,
        replies_count: 0,
        posts_count: 0,
      };
    }

    const alignedVals = scorable.map((t) => Number(t.aligned_score));
    const weights = scorable.map((t) => Math.min(Math.max(Number(t.token_count) || 10, 10), 128));
    const wSum = weights.reduce((a, b) => a + b, 0);
    const wMean = alignedVals.reduce((acc, a, i) => acc + a * weights[i], 0) / Math.max(wSum, 1);

    const flaggedFrac = flaggedCount / scorableCount;
    const flaggedOrLikelyFrac = (flaggedCount + likelyCount) / scorableCount;

    const perPostPcts = alignedVals.map((a) => calibratedTweetAiPct(a));
    const userAiScore = Math.round(perPostPcts.reduce((a, b) => a + b, 0) / scorableCount);

    let verdict = 'Likely Human';
    let level = 'human';
    if (userAiScore >= 70 && (flaggedCount >= 2 || (scorableCount === 1 && flaggedCount === 1))) {
      verdict = 'High-Confidence AI';
      level = 'high_ai';
    } else if (userAiScore >= 55 && (flaggedCount >= 1 || scorableCount >= 2)) {
      verdict = 'Likely AI';
      level = 'likely_ai';
    } else if (userAiScore >= 20 || (flaggedCount >= 1 && userAiScore >= 10)) {
      verdict = 'Mixed / Some AI';
      level = 'mixed';
    }

    return {
      subset: subsetLabel,
      verdict,
      verdict_level: level,
      user_ai_score: userAiScore,
      flagged_count: flaggedCount,
      likely_ai_count: likelyCount,
      uncertain_count: uncertainCount,
      human_count: humanCount,
      scorable_count: scorableCount,
      total_count: scorableCount,
      replies_count: repliesCount,
      posts_count: postsCount,
      flagged_fraction: Number(flaggedFrac.toFixed(4)),
      flagged_or_likely_fraction: Number(flaggedOrLikelyFrac.toFixed(4)),
      weighted_mean_aligned: Number(wMean.toFixed(4)),
    };
  };

  // ---- DOM extractors ----

  const isInsideQuotedCard = (el, article) => {
    if (!el || !article) return false;
    let cur = el.parentElement;
    while (cur && cur !== article) {
      if (cur.matches?.(ARTICLE)) return true;
      if (cur.getAttribute?.('role') === 'link') {
        if (
          cur.querySelector?.('[data-testid="User-Name"]') ||
          cur.querySelector?.('[data-testid="Tweet-User-Avatar"]')
        ) {
          return true;
        }
      }
      cur = cur.parentElement;
    }
    return false;
  };

  const isEmbeddedArticleNode = (el, root) => {
    if (!el) return false;
    if (
      el.matches?.('[data-testid="User-Name"], [data-testid="Tweet-User-Avatar"], [data-testid="card.wrapper"]') ||
      el.querySelector?.('[data-testid="User-Name"], [data-testid="Tweet-User-Avatar"], [data-testid="card.wrapper"]')
    ) {
      return true;
    }
    let cur = el.parentElement;
    while (cur && cur !== root) {
      if (
        cur.matches?.(
          `[data-testid="User-Name"], [data-testid="Tweet-User-Avatar"], [data-testid="card.wrapper"], ${ARTICLE}`,
        ) ||
        (cur.getAttribute?.('role') === 'link' &&
          cur.querySelector?.('[data-testid="User-Name"], [data-testid="Tweet-User-Avatar"]'))
      ) {
        return true;
      }
      cur = cur.parentElement;
    }
    return false;
  };

  const readNodeText = (el) => {
    if (!el) return '';
    if (typeof el.innerText === 'string') return el.innerText.trim();
    return String(el.textContent ?? '').trim();
  };

  const findOwnEl = (article, selector) => {
    if (!article) return null;
    for (const el of article.querySelectorAll(selector)) {
      if (el.closest?.(ARTICLE) === article && !isInsideQuotedCard(el, article)) return el;
    }
    return null;
  };

  const findOwnTweetTextEl = (article) => {
    if (!article || article.isConnected === false) return null;
    return findOwnEl(article, '[data-testid="tweetText"]');
  };

  const getArticleRichBlocks = (richView) => {
    if (!richView) return [];
    const blocks = [...richView.querySelectorAll('[data-block="true"]')];
    return blocks.filter((b) => !b.querySelector?.('[data-block="true"]') && !isEmbeddedArticleNode(b, richView));
  };

  const getTimelineArticleSiblings = (article) => {
    const cover = findOwnEl(article, '[data-testid="article-cover-image"]');
    if (!cover?.parentElement) return [];
    const children = [...(cover.parentElement.children || [])];
    return children.filter(
      (sib) =>
        sib !== cover &&
        !isInsideQuotedCard(sib, article) &&
        !sib.querySelector?.('[data-testid="User-Name"], [data-testid="Tweet-User-Avatar"]'),
    );
  };

  const extractArticleFromDom = (article) => {
    // 1. Full X Article detail view inside <article data-testid="twitterArticleReadView">
    const titleEl = findOwnEl(article, '[data-testid="twitter-article-title"]');
    const richView =
      findOwnEl(article, '[data-testid="twitterArticleRichTextView"]') ||
      findOwnEl(article, '[data-testid="longformRichTextComponent"]');

    if (titleEl || richView) {
      const title = readNodeText(titleEl);
      let body = '';
      if (richView) {
        const blocks = getArticleRichBlocks(richView);
        if (blocks.length > 0) {
          body = blocks.map(readNodeText).filter(Boolean).join('\n\n');
        }
        if (!body) {
          body = readNodeText(richView);
        }
      }
      const text = title && body ? (body.startsWith(title) ? body : `${title}\n\n${body}`) : title || body;
      if (text) {
        return {
          text,
          is_article: true,
          is_article_preview: false,
          article_title: title || null,
        };
      }
    }

    // 2. Timeline X Article card ([data-testid="article-cover-image"] + sibling title/preview divs)
    const siblings = getTimelineArticleSiblings(article);
    if (siblings.length > 0) {
      const parts = [];
      let cardTitle = null;
      for (const sib of siblings) {
        const raw = readNodeText(sib);
        if (!raw) continue;
        const lines = raw
          .split(/\n+/)
          .map((s) => s.trim())
          .filter(Boolean);
        if (!cardTitle && lines.length > 0) {
          cardTitle = lines[0] === 'Article' && lines.length > 1 ? lines[1] : lines[0];
        }
        parts.push(lines.join('\n\n'));
      }
      const text = parts.join('\n\n').trim();
      if (text) {
        return {
          text,
          is_article: true,
          is_article_preview: true,
          article_title: cardTitle,
        };
      }
    }

    return null;
  };

  const extractHandleFromArticle = (article) => {
    const nameBlock = article.querySelector('[data-testid="User-Name"]');
    if (nameBlock) {
      for (const a of nameBlock.querySelectorAll('a[href^="/"]')) {
        const href = a.getAttribute('href') || '';
        const m = /^\/([A-Za-z0-9_]{1,30})(?:\/)?$/.exec(href);
        if (m && !RESERVED_PATHS.has(m[1].toLowerCase())) return m[1];
      }
      const handleSpan = [...nameBlock.querySelectorAll('span')].find((el) =>
        /^@[A-Za-z0-9_]{1,30}$/.test(el.textContent?.trim() || ''),
      );
      if (handleSpan) return handleSpan.textContent.trim().slice(1);
    }
    const link =
      article.querySelector('a[href*="/status/"] time')?.closest('a') ?? article.querySelector('a[href*="/status/"]');
    const pm = /^\/([A-Za-z0-9_]{1,30})\/status\/(\d+)/.exec(link?.getAttribute('href') ?? '');
    if (pm && !RESERVED_PATHS.has(pm[1].toLowerCase())) return pm[1];
    return null;
  };

  const extractTweetFromArticle = (article) => {
    const handle = extractHandleFromArticle(article);
    if (!handle) return null;
    const handleLower = handle.toLowerCase();

    let tweetId = null;
    let url = null;
    for (const a of article.querySelectorAll('a[href*="/status/"]')) {
      if (isInsideQuotedCard(a, article) || a.closest?.('[data-testid="twitterArticleReadView"]')) continue;
      const m = /^\/([A-Za-z0-9_]{1,30})\/status\/(\d+)/.exec(a.getAttribute('href') ?? '');
      if (m && m[1].toLowerCase() === handleLower) {
        tweetId = m[2];
        url = `https://x.com/${m[1]}/status/${m[2]}`;
        break;
      }
    }
    if (!tweetId) {
      const routeMatch = /^\/([A-Za-z0-9_]{1,30})\/status\/(\d+)/.exec(location.pathname);
      if (routeMatch && routeMatch[1].toLowerCase() === handleLower) {
        tweetId = routeMatch[2];
        url = `https://x.com/${routeMatch[1]}/status/${routeMatch[2]}`;
      }
    }
    if (!tweetId) return null;

    const ownTextEl = findOwnTweetTextEl(article);
    const ownText = readNodeText(ownTextEl);
    const domArticle = !ownText || !cleanTweetText(ownText) ? extractArticleFromDom(article) : null;
    const text = domArticle ? domArticle.text : ownText;
    const ownTimeEl =
      [...article.querySelectorAll('time')].find(
        (t) => !isInsideQuotedCard(t, article) && !t.closest?.('[data-testid="twitterArticleReadView"]'),
      ) ?? article.querySelector('time');
    const createdAt = ownTimeEl?.getAttribute('datetime') ?? null;

    const replyingBanner = [...article.querySelectorAll('div')].some(
      (d) =>
        !d.closest?.('[data-testid="twitterArticleReadView"]') &&
        d.childElementCount <= 3 &&
        /^Replying to\s+@/i.test(d.textContent?.trim() || ''),
    );
    const onStatusPage = /^\/[^/]+\/status\/\d+/.test(location.pathname);
    const isFocal = onStatusPage && location.pathname.includes(`/status/${tweetId}`);
    const isReply = replyingBanner || (onStatusPage && !isFocal);

    const social = article.querySelector('[data-testid="socialContext"]')?.textContent?.trim() || '';
    const isRetweet = /reposted|retweeted/i.test(social);
    const nameBlock = article.querySelector('[data-testid="User-Name"]');
    const displayName = nameBlock?.querySelector('span')?.textContent?.trim() || null;
    const isVerified = !!nameBlock?.querySelector('[data-testid="icon-verified"]');
    const isProtected = !!nameBlock?.querySelector('[data-testid="icon-lock"]');

    return {
      id: tweetId,
      handle,
      author: { handle, name: displayName, blue: isVerified || null, protected: isProtected },
      text,
      url,
      created_at: createdAt,
      is_reply: isReply,
      is_retweet: isRetweet,
      is_article: !!domArticle,
      is_article_preview: domArticle ? !!domArticle.is_article_preview : false,
      article_id: null,
      article_title: domArticle?.article_title ?? null,
      metadata_source: 'dom',
    };
  };

  const extractDomProfileFromHeader = (handle) => {
    const primary = document.querySelector('[data-testid="primaryColumn"]');
    if (!primary) return { handle };
    const nameEl = primary.querySelector('[data-testid="UserName"]');
    const name = nameEl?.querySelector('span')?.textContent?.trim() || null;
    const blue = !!nameEl?.querySelector('[data-testid="icon-verified"]');
    const isProtected = !!nameEl?.querySelector('[data-testid="icon-lock"]');
    return { handle, name, blue: blue || null, protected: isProtected };
  };

  // ---- State & Caches ----

  let autoScoreEnabled = true;
  let hasPangramKey = null; // null until config hydrates; boolean thereafter
  let serverOffline = false;

  const richTweetsById = new Map(); // tweetId -> raw tweet from hook.js (full note_tweet text)
  const profilesByHandle = new Map(); // lowerHandle -> profile
  const scoredById = new Map(); // tweetId -> scoredTweet
  const scoredByHandle = new Map(); // lowerHandle -> Map(tweetId -> scoredTweet)
  const seenProfileTabs = new Map(); // lowerHandle -> Set('posts' | 'replies')
  const unavailableByHandle = new Map(); // lowerHandle -> { reason, message }
  const hydratedHandles = new Set(); // lowerHandle already queried from background session store

  // Scoring queue (priority queue: profile tweets & visible tweets)
  const queuedItems = new Map(); // tweetId -> tweet payload
  const inflightKeys = new Set(); // `${tweetId}:${'p'|'f'}` currently being scored
  const failedIds = new Set(); // tweetId whose last attempt failed (click to retry)
  let flushTimer = null;
  let activeBatches = 0;

  const inflightKeyFor = (id, item) => `${id}:${item?.is_article_preview ? 'p' : 'f'}`;
  const isTweetInflight = (id) => inflightKeys.has(`${id}:f`) || inflightKeys.has(`${id}:p`);

  const recordTextLen = (rec) => {
    if (!rec) return 0;
    if (Number.isFinite(rec.raw_text_len)) return rec.raw_text_len;
    return String(rec.raw_text || rec.cleaned_text || '').length;
  };

  const needsFullRescore = (cached, candidate) => {
    if (!cached || !candidate?.text) return false;
    const candLen = String(candidate.text).length;
    const cachedLen = recordTextLen(cached);
    if (candidate.is_article && !candidate.is_article_preview) {
      if (cached.is_article_preview || !cached.scorable) return true;
      if (candLen > Math.max(cachedLen * 2, cachedLen + 300)) return true;
    }
    if (!cached.scorable && isEligibleText(candidate.text)) return true;
    return false;
  };

  const isBetterScoredRecord = (existing, incoming) => {
    if (!existing) return true;
    if (!incoming) return false;
    const oldIsFullArt = !!existing.is_article && !existing.is_article_preview;
    const newIsPreview = !!incoming.is_article_preview;
    if (oldIsFullArt && newIsPreview) return false;
    if (incoming.is_article && !incoming.is_article_preview && existing.is_article_preview) return true;
    if (existing.scorable && !incoming.scorable) return false;
    if (!existing.scorable && incoming.scorable) return true;
    const oldLen = recordTextLen(existing);
    const newLen = recordTextLen(incoming);
    if (oldLen > 0 && newLen > 0 && oldLen > Math.max(newLen * 2, newLen + 300)) return false;
    return true;
  };

  const preferBaseTextOverRich = (baseTweet, rich) => {
    if (!baseTweet?.text) return false;
    if (!rich?.text) return true;
    if (baseTweet.is_article && !baseTweet.is_article_preview && rich.is_article_preview) return true;
    if (rich.is_article && !rich.is_article_preview && baseTweet.is_article_preview) return false;
    return String(baseTweet.text).length > String(rich.text).length + 40;
  };

  const mergeTweetWithRich = (baseTweet, rich) => {
    if (!rich) return baseTweet;
    if (!baseTweet) return rich;
    const useBaseText = preferBaseTextOverRich(baseTweet, rich);
    const isArticle = !!(baseTweet.is_article || rich.is_article);
    const isPreview = useBaseText
      ? !!baseTweet.is_article_preview
      : rich.is_article
        ? !!rich.is_article_preview
        : !!baseTweet.is_article_preview;
    return {
      ...baseTweet,
      ...rich,
      id: String(baseTweet.id || rich.id),
      handle: cleanHandle(rich.handle || baseTweet.handle),
      text: useBaseText ? baseTweet.text : rich.text,
      is_article: isArticle,
      is_article_preview: isArticle ? isPreview : false,
      article_id: rich.article_id ?? baseTweet.article_id ?? null,
      article_title: (useBaseText ? baseTweet.article_title : rich.article_title) ?? rich.article_title ?? baseTweet.article_title ?? null,
      created_at: rich.created_at || baseTweet.created_at || null,
      is_reply: rich.is_reply ?? !!baseTweet.is_reply,
      reply_to: rich.reply_to ?? baseTweet.reply_to ?? null,
      reply_to_post: rich.reply_to_post ?? baseTweet.reply_to_post ?? null,
      parent_text: rich.parent_text ?? baseTweet.parent_text ?? null,
      metadata_source: useBaseText && !rich.is_article ? baseTweet.metadata_source || 'dom' : rich.metadata_source || baseTweet.metadata_source || 'dom',
    };
  };

  const upsertRichTweet = (t) => {
    if (!t?.id) return;
    const id = String(t.id);
    const prev = richTweetsById.get(id);
    if (!prev) {
      richTweetsById.set(id, t);
      return;
    }
    const prevIsFullArt = !!prev.is_article && !prev.is_article_preview;
    const nextIsFullArt = !!t.is_article && !t.is_article_preview;
    const nextIsPreview = !!t.is_article_preview;
    const prevLen = String(prev.text || '').length;
    const nextLen = String(t.text || '').length;
    if ((prevIsFullArt && nextIsPreview) || (nextLen < prevLen && !(nextIsFullArt && prev.is_article_preview))) {
      richTweetsById.set(id, {
        ...t,
        ...prev,
        author: mergeProfile(t.author, prev.author),
        metrics: prev.metrics ?? t.metrics ?? null,
        article_id: prev.article_id ?? t.article_id ?? null,
        article_title: prev.article_title ?? t.article_title ?? null,
      });
      return;
    }
    richTweetsById.set(id, {
      ...prev,
      ...t,
      author: mergeProfile(prev.author, t.author),
      article_id: t.article_id ?? prev.article_id ?? null,
      article_title: t.article_title ?? prev.article_title ?? null,
    });
  };

  // Map from article DOM element -> currently observed tweetId
  const articleMeta = new WeakMap();

  // Only one tweet report is active. Results outlive the overlay.
  let report = null;

  // Profile popover state
  const popoverState = {
    open: false,
    handle: null,
    subset: 'all', // 'all' | 'posts' | 'replies'
    copyStatus: null,
  };
  let popoverEl = null;

  // ---- Raw 5-tone token highlighting on X's live tweet DOM (zero DOM mutation via CSS.highlights) ----

  const HL_TONES = ['human_strong', 'human_mild', 'ai_mild', 'ai_strong'];
  const HL_REG_NAMES = [];
  for (const tone of HL_TONES) {
    HL_REG_NAMES.push(`sg-hl-${tone}-light`, `sg-hl-${tone}-dark`);
  }

  const detectXThemeMode = () => {
    try {
      const bg = getComputedStyle(document.body).backgroundColor || '';
      const m = /rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)/.exec(bg);
      if (m) {
        const lum = 0.2126 * Number(m[1]) + 0.7152 * Number(m[2]) + 0.0722 * Number(m[3]);
        return lum < 128 ? 'dark' : 'light';
      }
    } catch {
      // ignore
    }
    return window.matchMedia?.('(prefers-color-scheme: dark)')?.matches ? 'dark' : 'light';
  };

  const clearTweetTextHighlight = () => {
    try {
      if (typeof CSS !== 'undefined' && CSS.highlights) {
        for (const name of HL_REG_NAMES) CSS.highlights.delete(name);
      }
    } catch {
      // ignore
    }
  };

  const normCharForAlign = (ch) => {
    if (!ch) return '';
    if (/\s/.test(ch)) return ' ';
    if (ch === '\u2018' || ch === '\u2019') return "'";
    if (ch === '\u201c' || ch === '\u201d') return '"';
    return ch;
  };

  const isLikelyEmojiCodeUnit = (str, idx) => {
    const c = str.charCodeAt(idx);
    // Surrogate pairs, variation selectors, ZWJ, dingbats, symbols that X swaps for <img> emojis.
    return (c >= 0xd800 && c <= 0xdfff) || c === 0xfe0f || c === 0x200d || (c >= 0x2600 && c <= 0x27bf);
  };

  const buildDomHighlightRanges = (tweetTextEl, cleanedText, highlights, targetByTone) => {
    const roots = Array.isArray(tweetTextEl) ? tweetTextEl.filter(Boolean) : tweetTextEl ? [tweetTextEl] : [];
    if (roots.length === 0 || !cleanedText || !Array.isArray(highlights) || highlights.length === 0) {
      return;
    }

    // Collect every character position across all DOM text nodes inside the tweet or article roots,
    // skipping any embedded tweets or link cards inside an X Article body.
    const domChars = [];
    let prevTextParent = null;
    for (let rIdx = 0; rIdx < roots.length; rIdx++) {
      const rootEl = roots[rIdx];
      let firstCharInRoot = domChars.length > 0;
      const walker = document.createTreeWalker(rootEl, NodeFilter.SHOW_TEXT);
      let node;
      while ((node = walker.nextNode())) {
        const parent = node.parentElement;
        if (parent && parent !== rootEl && isEmbeddedArticleNode(parent, rootEl)) continue;
        const val = node.nodeValue || '';
        if (!val) continue;
        let boundary = firstCharInRoot || (prevTextParent !== null && parent !== prevTextParent);
        for (let off = 0; off < val.length; off++) {
          domChars.push({
            node,
            offset: off,
            ch: val[off],
            norm: normCharForAlign(val[off]),
            blockBreak: boundary,
          });
          boundary = false;
          firstCharInRoot = false;
        }
        prevTextParent = parent;
      }
    }
    if (domChars.length === 0) return;

    // Monotonically align cleanedText[0..N-1] onto domChars[0..M-1], tolerating stripped
    // leading @reply mentions, t.co links, <img> emojis, and minor whitespace normalization.
    const n = cleanedText.length;
    const m = domChars.length;
    const domIdx = new Int32Array(n).fill(-1);

    // Anchor start using first visible non-emoji word so leading @mentions or leading <img> emojis skip cleanly.
    let i = 0;
    let j = 0;
    const anchorMatch = /[A-Za-z0-9@#]{3,12}/.exec(cleanedText);
    if (anchorMatch && anchorMatch.index < 80) {
      const needle = anchorMatch[0];
      const needleCleanPos = anchorMatch.index;
      let foundAnchor = -1;
      for (let probe = 0; probe < Math.min(m, 140); probe++) {
        if (domChars[probe].norm !== normCharForAlign(needle[0])) continue;
        let ok = true;
        for (let k = 1; k < needle.length; k++) {
          if (probe + k >= m || domChars[probe + k].norm !== normCharForAlign(needle[k])) {
            ok = false;
            break;
          }
        }
        if (ok) {
          foundAnchor = probe;
          break;
        }
      }
      if (foundAnchor >= 0) {
        // Align characters before needle if needle wasn't at index 0.
        if (needleCleanPos > 0) {
          let bi = needleCleanPos - 1;
          let bj = foundAnchor - 1;
          while (bi >= 0 && bj >= 0) {
            if (isLikelyEmojiCodeUnit(cleanedText, bi)) {
              bi--;
              continue;
            }
            if (normCharForAlign(cleanedText[bi]) === domChars[bj].norm) {
              domIdx[bi] = bj;
              bi--;
              bj--;
            } else {
              break;
            }
          }
        }
        i = needleCleanPos;
        j = foundAnchor;
      }
    }

    while (i < n && j < m) {
      const nc = normCharForAlign(cleanedText[i]);
      if (domChars[j].norm === nc) {
        domIdx[i] = j;
        i++;
        j++;
        continue;
      }
      if (isLikelyEmojiCodeUnit(cleanedText, i)) {
        i++;
        continue;
      }
      if (nc === ' ') {
        if (domChars[j].blockBreak) {
          i++;
          continue;
        }
        if (j > 0 && domChars[j - 1].norm === ' ') {
          domIdx[i] = j - 1;
          i++;
          continue;
        }
      }
      if (domChars[j].norm === ' ') {
        j++;
        continue;
      }
      // Look ahead in DOM (e.g., stripped t.co URL or inline mention artifact).
      let foundDom = -1;
      const domLim = Math.min(m, j + 48);
      for (let dj = j + 1; dj < domLim; dj++) {
        if (domChars[dj].norm === nc) {
          if (i + 1 >= n || dj + 1 >= m || domChars[dj + 1].norm === normCharForAlign(cleanedText[i + 1])) {
            foundDom = dj;
            break;
          }
        }
      }
      if (foundDom >= 0) {
        domIdx[i] = foundDom;
        i++;
        j = foundDom + 1;
        continue;
      }
      // Look ahead in cleanedText (e.g., truncated DOM preview or entity difference).
      let foundClean = -1;
      const clLim = Math.min(n, i + 10);
      for (let ci = i + 1; ci < clLim; ci++) {
        if (normCharForAlign(cleanedText[ci]) === domChars[j].norm) {
          foundClean = ci;
          break;
        }
      }
      if (foundClean >= 0) {
        i = foundClean;
        continue;
      }
      i++;
    }

    for (const seg of highlights) {
      const tone = seg?.tone;
      if (!tone || tone === 'neutral' || !(tone in targetByTone)) continue;
      const s = Math.max(0, Math.min(n, Number(seg.start) || 0));
      const e = Math.max(s, Math.min(n, Number(seg.end) || 0));
      if (e <= s) continue;

      let firstD = -1;
      let lastD = -1;
      for (let ci = s; ci < e; ci++) {
        const d = domIdx[ci];
        if (d >= 0) {
          if (firstD < 0) firstD = d;
          lastD = d;
        }
      }
      if (firstD < 0 || lastD < firstD) continue;

      let runNode = domChars[firstD].node;
      let runStart = domChars[firstD].offset;
      let runEnd = runStart + 1;
      for (let d = firstD + 1; d <= lastD; d++) {
        const cur = domChars[d];
        if (cur.node === runNode && cur.offset === runEnd) {
          runEnd = cur.offset + 1;
        } else {
          try {
            const r = document.createRange();
            r.setStart(runNode, runStart);
            r.setEnd(runNode, runEnd);
            targetByTone[tone].push(r);
          } catch {
            // ignore
          }
          runNode = cur.node;
          runStart = cur.offset;
          runEnd = runStart + 1;
        }
      }
      try {
        const r = document.createRange();
        r.setStart(runNode, runStart);
        r.setEnd(runNode, runEnd);
        targetByTone[tone].push(r);
      } catch {
        // ignore
      }
    }
  };

  const findTweetHighlightRoots = (article) => {
    if (!article || article.isConnected === false) return [];
    const ownTextEl = findOwnTweetTextEl(article);
    if (ownTextEl && cleanTweetText(readNodeText(ownTextEl))) {
      return [ownTextEl];
    }

    // Full X Article view: title + non-embedded rich-text blocks (or richView fallback)
    const titleEl = findOwnEl(article, '[data-testid="twitter-article-title"]');
    const richView =
      findOwnEl(article, '[data-testid="twitterArticleRichTextView"]') ||
      findOwnEl(article, '[data-testid="longformRichTextComponent"]');
    if (titleEl || richView) {
      const roots = [];
      if (titleEl) roots.push(titleEl);
      if (richView) {
        const blocks = getArticleRichBlocks(richView);
        if (blocks.length > 0) roots.push(...blocks);
        else roots.push(richView);
      }
      return roots;
    }

    // Timeline X Article card: sibling text containers next to [data-testid="article-cover-image"]
    const siblings = getTimelineArticleSiblings(article);
    if (siblings.length > 0) return siblings;

    return ownTextEl ? [ownTextEl] : [];
  };

  const syncAllTweetHighlights = () => {
    clearTweetTextHighlight();
    if (!report) return;
    if (typeof CSS === 'undefined' || !CSS.highlights || typeof Highlight !== 'function') return;

    const byTone = {
      human_strong: [],
      human_mild: [],
      ai_mild: [],
      ai_strong: [],
    };

    const { tid, article, pangram } = report;
    const rec = pangram ? pangramById.get(tid)?.result : scoredById.get(tid);
    if (pangram && differentPangramText(rec, scoredById.get(tid))) return;
    if (!rec || rec.scorable === false || !rec.highlights?.length) return;
    const roots = findTweetHighlightRoots(article);
    if (roots.length === 0) return;
    buildDomHighlightRanges(roots, rec.cleaned_text || rec.raw_text || '', rec.highlights, byTone);

    const theme = detectXThemeMode();
    for (const tone of HL_TONES) {
      const ranges = byTone[tone];
      if (ranges.length > 0) {
        try {
          CSS.highlights.set(`sg-hl-${tone}-${theme}`, new Highlight(...ranges));
        } catch {
          // ignore
        }
      }
    }
  };

  // Keep paid results separate from the passive scores used by icons and account averages.
  const pangramById = new Map();

  const selectChecker = async (tid, pangram) => {
    const rec = scoredById.get(tid);
    if (report?.tid !== tid || !rec?.scorable) return;
    report.pangram = pangram;
    const prior = pangramById.get(tid);
    if (!pangram || prior?.pending || prior?.result) {
      refreshReport();
      return;
    }
    if (hasPangramKey === false) {
      pangramById.set(tid, {
        missingKey: true,
        error: 'Add your Pangram API key in the SpamGram extension popup to run a second-opinion check.',
      });
      refreshReport();
      return;
    }
    pangramById.set(tid, { pending: true });
    refreshReport();
    try {
      const resp = await sendBg({ type: 'spamgram-pangram', id: tid, cleaned_text: rec.cleaned_text });
      if (resp?.ok && resp.data?.prediction_short) {
        pangramById.set(tid, { result: resp.data });
      } else {
        pangramById.set(tid, {
          missingKey: !!resp?.missingKey,
          error: resp?.error || 'Pangram unavailable.',
        });
      }
    } catch {
      pangramById.set(tid, { error: 'Could not reach Pangram.' });
    }
    refreshReport();
  };

  // Pangram collapses whitespace. Keep an older paid verdict, but never paint it onto changed text.
  const normalizedText = text => text.trim().replace(/\s+/gu, ' ');
  const differentPangramText = (result, rec) =>
    result?.cleaned_text && rec?.cleaned_text &&
    normalizedText(result.cleaned_text) !== normalizedText(rec.cleaned_text);

  const reportResult = (level, title, detail = '', { score, scoreLabel = 'AI score', action = '' } = {}) => {
    const icon = level === 'loading'
      ? '<span class="sg-inline-spinner"></span>'
      : ICONS[level] || ICONS.uncertain;
    return {
      level,
      html: `
        <div class="sg-result-icon" aria-hidden="true">${icon}</div>
        <div class="sg-result-copy">
          <strong>${esc(title)}</strong>
          ${detail ? `<div class="sg-result-detail">${detail}</div>` : ''}
        </div>
        ${score == null ? '' : `<div class="sg-result-score" aria-label="${score}% ${scoreLabel}">
          <strong>${score}%</strong><span>${scoreLabel}</span>
        </div>`}
        ${action}`,
    };
  };

  const pangramVerdict = (state, rec) => {
    if (state?.missingKey) {
      return reportResult('uncertain', 'Pangram API key needed', esc(state.error));
    }
    if (state?.error) {
      return reportResult('error', 'Pangram unavailable', esc(state.error), {
        action: '<button type="button" class="sg-inline-retry" data-sg-checker="pangram">Retry</button>',
      });
    }
    const result = state?.result;
    if (!result) return reportResult('loading', 'Checking Pangram…');

    const label = result.prediction_short;
    const level = label === 'AI' ? 'bot' : label === 'Human' ? 'human' : label === 'Mixed' ? 'mixed' : 'uncertain';
    const title = label === 'AI' ? 'AI-generated' : label === 'Human' ? 'Human-written' : label;
    const score = Number.isFinite(result.fraction_ai) ? Math.round(100 * result.fraction_ai) : null;
    const assisted = Math.round(100 * result.fraction_ai_assisted);
    const detail = differentPangramText(result, rec)
      ? 'Saved result for different text'
      : assisted > 0 ? `${assisted}% AI-assisted` : '';
    return reportResult(level, title, detail, { score, scoreLabel: 'AI-generated' });
  };

  const spamGramVerdict = (rec, entry) => {
    if (rec && needsFullRescore(rec, entry.snapshot) && (isTweetInflight(entry.tid) || queuedItems.has(entry.tid))) {
      return reportResult('loading', 'Scoring full article…');
    }
    if (rec ? !rec.scorable && !needsFullRescore(rec, entry.snapshot) : entry.snapshot && !isEligibleText(entry.snapshot.text)) {
      return reportResult('too_short', 'Too short to score', 'Try a longer post for a reliable result.');
    }
    if (!rec && failedIds.has(entry.tid)) {
      return reportResult('error', 'Couldn’t score this post', 'Check your connection.', {
        action: '<button type="button" class="sg-inline-retry" data-sg-retry>Retry</button>',
      });
    }
    if (!rec || !rec.scorable) {
      return reportResult('loading', entry.snapshot?.is_article ? 'Checking this article…' : 'Checking this post…');
    }

    const tier = classifyTweetTier(rec);
    const title = tier === 'bot' ? 'Likely AI' : tier === 'human' ? 'Likely human' : 'Uncertain';
    const score = rec.aligned_score != null ? calibratedTweetAiPct(rec.aligned_score) : null;
    const handle = entry.handle;
    const posts = handle ? getAuthorScoredList(handle) : [];
    const authorLink =
      posts.length > 1
        ? (() => {
            const summary = summarizeScoredTweets(posts, 'all');
            return `<a class="sg-inline-author" href="https://x.com/${esc(handle)}"
        title="Average AI score across ${summary.scorable_count} posts">@${esc(handle)} · ${summary.user_ai_score}% avg</a>`;
          })()
        : '';

    const isArticle = !!(rec.is_article || entry.snapshot?.is_article);
    const isPreview = !!rec.is_article_preview;
    let detail;
    if (isPreview) {
      const previewNote = 'Article preview · open article for full score';
      detail = authorLink ? `${previewNote}${authorLink}` : previewNote;
    } else if (isArticle) {
      detail = authorLink
        ? `Article${authorLink}`
        : `Article · ${tier === 'uncertain' ? 'No clear signal' : 'High confidence'}`;
    } else {
      detail = authorLink || (tier === 'uncertain' ? 'No clear signal' : 'High confidence');
    }
    return reportResult(tier, title, detail, { score });
  };

  const buildReportContent = (tid, entry) => {
    const rec = scoredById.get(tid);
    const state = pangramById.get(tid);
    const showPangram = !!entry.pangram;
    const verdict = showPangram ? pangramVerdict(state, rec) : spamGramVerdict(rec, entry);
    const hint = state?.result ? 'View Pangram result'
      : state?.pending ? 'Checking Pangram…'
      : hasPangramKey === false ? 'Add your Pangram API key in extension settings to enable Pangram checks.'
      : 'Send post text to Pangram using your saved API key.';
    const mark = '<circle cx="12" cy="12" r="10"/><path d="M15 8.5c-1.5-2-6-1.5-6 1 0 3.5 6 1.5 6 5 0 2.5-4.5 3-6 1M12 5.5v2m0 9v2"/>';
    const marker = state?.result ? '' : state?.pending
      ? (showPangram ? '' : '<i class="sg-inline-spinner"></i>')
      : `<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${mark}</svg>`;
    const controls = rec?.scorable || showPangram ? `
      <div class="sg-checkers" role="group" aria-label="Checker">
        <button type="button" data-sg-checker="spamgram" aria-pressed="${!showPangram}"><span>SpamGram</span></button>
        <button type="button" data-sg-checker="pangram" aria-pressed="${showPangram}"
          title="${hint}" aria-label="Pangram. ${hint}">
          <span>Pangram${marker}</span>
        </button>
      </div>` : '<strong class="sg-report-name">SpamGram</strong>';
    return {
      level: verdict.level,
      html: `<div class="sg-report-head">
        ${controls}
        <button type="button" class="sg-inline-close" data-sg-inline-close aria-label="Close report" title="Close (Esc)">
          <svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M5 5l14 14M19 5 5 19"/></svg>
        </button>
      </div>
      <div class="sg-result" role="status" aria-atomic="true">${verdict.html}</div>`,
    };
  };

  const closeReport = ({ restoreFocus = false } = {}) => {
    if (!report) return;
    const { btn, el, frame } = report;
    report = null;
    cancelAnimationFrame(frame);
    el.remove();
    btn.removeAttribute('data-sg-active');
    btn.removeAttribute('aria-controls');
    btn.setAttribute('aria-expanded', 'false');
    clearTweetTextHighlight();
    if (restoreFocus && btn.isConnected) btn.focus({ preventScroll: true });
  };

  // Worth It moves cards with transforms, without scroll or resize events. Track only
  // the open report, reading geometry before any writes and never resizing the card.
  const trackReport = () => {
    if (!report) return;
    const { btn, tid, el } = report;
    const rect = btn.getBoundingClientRect();
    const width = document.documentElement.clientWidth;
    const height = document.documentElement.clientHeight;
    if (!btn.isConnected || btn.dataset.sgTweetId !== tid || !rect.width || !rect.height ||
        rect.bottom <= 0 || rect.top >= height || rect.right <= 0 || rect.left >= width ||
        btn.checkVisibility?.({ visibilityProperty: true, opacityProperty: true }) === false) {
      closeReport();
      return;
    }
    const margin = 8;
    const gap = 9;
    const left = Math.max(margin, Math.min(rect.right - el.offsetWidth, width - el.offsetWidth - margin));
    const above = rect.top - gap - el.offsetHeight;
    const top = above >= margin ? above : Math.max(margin, Math.min(rect.bottom + gap, height - el.offsetHeight - margin));
    const transform = `translate(${Math.round(left)}px, ${Math.round(top)}px)`;
    if (el.style.transform !== transform) el.style.transform = transform;
    report.frame = requestAnimationFrame(trackReport);
  };

  const refreshReport = () => {
    if (!report) return;
    const { el, tid } = report;
    const { level, html } = buildReportContent(tid, report);
    if (report.html !== html) {
      report.html = html;
      el.dataset.level = level;
      const focused = el.contains(document.activeElement) ? document.activeElement : null;
      el.innerHTML = html;
      if (focused) {
        const selector = focused.hasAttribute('data-sg-inline-close') ? '[data-sg-inline-close]'
          : focused.dataset.sgChecker ? `[data-sg-checker="${CSS.escape(focused.dataset.sgChecker)}"]` : 'button';
        el.querySelector(selector)?.focus({ preventScroll: true });
      }
    }
    syncAllTweetHighlights();
  };

  const toggleReport = (article, btn, tid, handle, meta) => {
    const same = report?.btn === btn;
    closeReport();
    if (same) return;
    closePopover();

    const el = document.createElement('aside');
    el.id = REPORT_ID;
    el.style.colorScheme = detectXThemeMode();
    el.setAttribute('role', 'dialog');
    el.setAttribute('aria-label', 'SpamGram AI summary');
    report = { tid, article, btn, el, handle: cleanHandle(handle), snapshot: meta };
    btn.dataset.sgActive = 'true';
    btn.setAttribute('aria-controls', REPORT_ID);
    btn.setAttribute('aria-expanded', 'true');
    el.addEventListener('click', (e) => {
      e.stopPropagation();
      const checker = e.target.closest('[data-sg-checker]');
      if (checker && e.isTrusted && checker.getAttribute('aria-pressed') !== 'true') {
        selectChecker(tid, checker.dataset.sgChecker === 'pangram');
      } else if (e.target.closest('[data-sg-inline-close]')) {
        closeReport({ restoreFocus: true });
      } else if (e.target.closest('[data-sg-retry]')) {
        failedIds.delete(tid);
        enqueueTweetForScoring(articleMeta.get(article) || meta, { force: true });
        refreshReport();
      }
    });
    const existingRec = scoredById.get(tid);
    if ((!existingRec || needsFullRescore(existingRec, meta)) && isEligibleText(meta?.text)) {
      enqueueTweetForScoring(meta, { force: true });
      applyPillElement(btn, tid, meta);
    }
    hydrateAuthorHistory(handle);
    refreshReport();
    document.body.append(el);
    trackReport();
    if (btn.matches(':focus-visible')) el.querySelector('button')?.focus({ preventScroll: true });
  };

  const sendBg = (msg) =>
    new Promise((resolve) => {
      if (!chrome.runtime?.id) return resolve({ ok: false, error: 'Extension reloaded — refresh tab.' });
      chrome.runtime.sendMessage(msg, (resp) => {
        if (chrome.runtime.lastError) return resolve({ ok: false, error: chrome.runtime.lastError.message });
        resolve(resp ?? { ok: false, error: 'No response from SpamGram background.' });
      });
    });

  const recordScoredTweet = (rec) => {
    if (!rec?.id) return;
    const id = String(rec.id);
    const normalized = rec.raw_text_len != null ? rec : { ...rec, raw_text_len: recordTextLen(rec) };
    const existing = scoredById.get(id);
    if (!isBetterScoredRecord(existing, normalized)) return;
    scoredById.set(id, normalized);
    if (popoverState.open && normalized.handle?.toLowerCase() === popoverState.handle.toLowerCase()) {
      schedulePopoverUpdate();
    }
    failedIds.delete(id);
    if (normalized.handle) {
      const lower = normalized.handle.toLowerCase();
      if (!scoredByHandle.has(lower)) scoredByHandle.set(lower, new Map());
      scoredByHandle.get(lower).set(id, normalized);
    }
  };

  const getAuthorScoredList = (handle) => {
    const lower = cleanHandle(handle).toLowerCase();
    const m = scoredByHandle.get(lower);
    if (!m) return [];
    return sortNewestFirst([...m.values()].filter((t) => t?.scorable));
  };

  const countPendingForHandle = (handle) => {
    const lower = cleanHandle(handle).toLowerCase();
    let n = 0;
    for (const item of queuedItems.values()) {
      if ((item.handle || '').toLowerCase() === lower) n++;
    }
    const seenInflight = new Set();
    for (const ikey of inflightKeys) {
      const id = ikey.slice(0, ikey.lastIndexOf(':'));
      if (seenInflight.has(id)) continue;
      seenInflight.add(id);
      const rich = richTweetsById.get(id);
      if ((rich?.handle || '').toLowerCase() === lower) n++;
    }
    return n;
  };

  // ---- Micro-batched passive scoring queue ----

  const enqueueTweetForScoring = (tweet, { force = false } = {}) => {
    if (!autoScoreEnabled && !force) return;
    if (!tweet?.id || !tweet.text) return;
    const id = String(tweet.id);

    const rich = richTweetsById.get(id);
    const baseMerged = mergeTweetWithRich(tweet, rich);
    if (!isEligibleText(baseMerged.text)) return;

    const cached = scoredById.get(id);
    const upgrade = needsFullRescore(cached, baseMerged);
    const ikey = inflightKeyFor(id, baseMerged);
    if (!force && !upgrade && (cached || isTweetInflight(id) || queuedItems.has(id) || failedIds.has(id))) return;
    if (!force && inflightKeys.has(ikey)) return;
    if (queuedItems.has(id)) {
      const prevQueued = queuedItems.get(id);
      const prevFull = !!prevQueued.is_article && !prevQueued.is_article_preview;
      const nextFull = !!baseMerged.is_article && !baseMerged.is_article_preview;
      const replacesQueue =
        (nextFull && prevQueued.is_article_preview) ||
        (!prevFull && String(baseMerged.text).length > String(prevQueued.text || '').length);
      if (!force && !replacesQueue) return;
    }

    const handle = cleanHandle(baseMerged.handle);
    const handleLower = handle.toLowerCase();
    const cachedProfile = handleLower ? profilesByHandle.get(handleLower) : null;
    if (baseMerged.author?.protected || tweet.author?.protected || rich?.author?.protected || cachedProfile?.protected) {
      return;
    }

    // Send only the minimal public fields required to score the post and show profile averages.
    const minimalPayload = {
      id,
      handle,
      text: baseMerged.text,
      url: baseMerged.url || (handle ? `https://x.com/${handle}/status/${id}` : null),
      created_at: baseMerged.created_at ?? null,
      is_reply: !!baseMerged.is_reply,
      is_article: !!baseMerged.is_article,
      is_article_preview: !!baseMerged.is_article_preview,
      article_id: baseMerged.article_id ?? null,
      article_title: baseMerged.article_title ?? null,
    };
    failedIds.delete(id);
    queuedItems.set(id, minimalPayload);
    scheduleFlush();
  };

  const scheduleFlush = (delay = BATCH_DEBOUNCE_MS) => {
    if (flushTimer) return;
    flushTimer = setTimeout(() => {
      flushTimer = null;
      flushScoreQueue();
    }, delay);
  };

  const flushScoreQueue = async () => {
    if (activeBatches >= MAX_CONCURRENT_BATCHES || queuedItems.size === 0) return;

    // Take up to MAX_BATCH_SIZE tweets; prioritize current profile's tweets if on a profile page.
    const route = parseProfileRoute();
    const priorityLower = route?.handle?.toLowerCase() ?? null;
    const entries = [...queuedItems.entries()];
    if (priorityLower) {
      entries.sort((a, b) => {
        const aP = (a[1].handle || '').toLowerCase() === priorityLower ? 0 : 1;
        const bP = (b[1].handle || '').toLowerCase() === priorityLower ? 0 : 1;
        return aP - bP;
      });
    }

    const batch = entries.slice(0, MAX_BATCH_SIZE).map(([, item]) => item);
    const batchKeys = batch.map((item) => inflightKeyFor(item.id, item));
    for (let i = 0; i < batch.length; i++) {
      queuedItems.delete(batch[i].id);
      inflightKeys.add(batchKeys[i]);
    }

    // Update pills on screen to loading state if needed.
    updateVisiblePillsForIds(batch.map((t) => t.id));
    renderProfileCard();

    activeBatches++;
    try {
      const resp = await sendBg({
        type: 'spamgram-score-tweets',
        items: batch,
      });
      if (resp?.ok && resp.results) {
        serverOffline = false;
        for (const rec of Object.values(resp.results)) {
          recordScoredTweet(rec);
        }
      } else {
        serverOffline = true;
        for (const item of batch) {
          if (!scoredById.has(item.id)) failedIds.add(item.id);
        }
      }
    } finally {
      for (const ikey of batchKeys) inflightKeys.delete(ikey);
      activeBatches--;
      updateVisiblePillsForIds(batch.map((t) => t.id));
      renderProfileCard();
      refreshReport();
      if (queuedItems.size > 0) scheduleFlush(40);
    }
  };

  // ---- Passive hook listener (zero X network requests) ----

  window.addEventListener('message', (event) => {
    if (event.source !== window || !event.data) return;

    if (Array.isArray(event.data.spamgramTweets)) {
      const route = parseProfileRoute();
      const routeLower = route?.handle?.toLowerCase() ?? null;
      for (const t of event.data.spamgramTweets) {
        if (!t?.id) continue;
        const id = String(t.id);
        upsertRichTweet(t);
        if (t.author?.handle) {
          const lower = t.author.handle.toLowerCase();
          profilesByHandle.set(lower, mergeProfile(profilesByHandle.get(lower), t.author));
        }
        // Upgrade preview-scored articles immediately when full GraphQL content arrives,
        // and enqueue passively loaded profile tweets immediately on profile pages.
        if (
          needsFullRescore(scoredById.get(id), t) ||
          (routeLower && (t.handle || '').toLowerCase() === routeLower)
        ) {
          enqueueTweetForScoring(t);
        }
      }
      scheduleScan();
    }

    if (event.data.spamgramUserUnavailable?.handle) {
      const u = event.data.spamgramUserUnavailable;
      unavailableByHandle.set(u.handle.toLowerCase(), u);
      renderProfileCard();
    }

    if (event.data.spamgramUserProfile?.handle) {
      const p = event.data.spamgramUserProfile;
      const lower = p.handle.toLowerCase();
      profilesByHandle.set(lower, mergeProfile(profilesByHandle.get(lower), p));
      renderProfileCard();
    }

    if (event.data.spamgramUserTimeline?.handle) {
      const tl = event.data.spamgramUserTimeline;
      const lower = tl.handle.toLowerCase();
      if (tl.profile) profilesByHandle.set(lower, mergeProfile(profilesByHandle.get(lower), tl.profile));
      if (!seenProfileTabs.has(lower)) seenProfileTabs.set(lower, new Set());
      if (
        tl.op === 'UserTweets' ||
        tl.op === 'UserOriginalsTimeline' ||
        tl.op === 'UserArticlesTweets' ||
        tl.op === 'UserArticlesTimeline' ||
        tl.op === 'UserHighlightsTweets'
      ) {
        seenProfileTabs.get(lower).add('posts');
      } else if (tl.op === 'UserRepliesTimeline' || tl.op === 'UserTweetsAndReplies') {
        seenProfileTabs.get(lower).add('replies');
      }

      if (Array.isArray(tl.tweets)) {
        for (const t of tl.tweets) {
          if (!t?.id) continue;
          upsertRichTweet(t);
          enqueueTweetForScoring(t);
        }
      }
      renderProfileCard();
    }
  });

  // ---- Per-tweet calm status icons & IntersectionObserver ----

  const pillDescriptor = (tweetId, tweetMeta = null) => {
    const rec = scoredById.get(tweetId);
    const stalePreview = !!(rec && needsFullRescore(rec, tweetMeta));
    if (stalePreview && (isTweetInflight(tweetId) || queuedItems.has(tweetId))) {
      return {
        icon: ICONS.pending,
        level: 'pending',
        aria: 'Scoring full article with SpamGram',
        title: 'Scoring full article with SpamGram…',
      };
    }
    if (rec && !(stalePreview && !rec.scorable)) {
      const tier = classifyTweetTier(rec);
      const previewSuffix = rec.is_article_preview ? ' (article preview — open article for full score)' : '';
      if (tier === 'too_short') {
        return {
          icon: ICONS.too_short,
          level: 'too_short',
          aria: 'Too short to score reliably',
          title: 'Too short to score reliably (<10 words) · click for details',
        };
      }
      if (tier === 'bot') {
        return {
          icon: ICONS.bot,
          level: 'bot',
          aria: 'High-confidence AI / bot',
          title: `High-confidence AI / bot${previewSuffix} · click for details`,
        };
      }
      if (tier === 'human') {
        return {
          icon: ICONS.human,
          level: 'human',
          aria: 'High-confidence human',
          title: `High-confidence human${previewSuffix} · click for details`,
        };
      }
      return {
        icon: ICONS.uncertain,
        level: 'uncertain',
        aria: 'Uncertain / borderline',
        title: `Uncertain — not confident enough to call human or bot${previewSuffix} · click for details`,
      };
    }

    if (tweetMeta && !isEligibleText(tweetMeta.text)) {
      return {
        icon: ICONS.too_short,
        level: 'too_short',
        aria: 'Too short to score reliably',
        title: 'Too short to score reliably (<10 words) · click for details',
      };
    }
    if (failedIds.has(tweetId)) {
      return {
        icon: ICONS.error,
        level: 'error',
        aria: 'SpamGram server unreachable',
        title: 'SpamGram server unreachable — click to retry',
      };
    }
    if (isTweetInflight(tweetId) || queuedItems.has(tweetId)) {
      return {
        icon: ICONS.pending,
        level: 'pending',
        aria: 'Scoring with SpamGram',
        title: 'Scoring with SpamGram…',
      };
    }
    if (!autoScoreEnabled) {
      return {
        icon: ICONS.idle,
        level: 'idle',
        aria: 'Not scored yet',
        title: 'Not scored yet — click to score',
      };
    }
    return {
      icon: ICONS.pending,
      level: 'pending',
      aria: 'Queued for SpamGram scoring',
      title: 'Waiting to score…',
    };
  };

  const applyPillElement = (btn, tweetId, tweetMeta = null) => {
    const desc = pillDescriptor(tweetId, tweetMeta);
    if (!desc) {
      btn.remove();
      return;
    }
    if (btn.dataset.sgLevel !== desc.level || !btn.firstElementChild) {
      btn.innerHTML = desc.icon;
      btn.dataset.sgLevel = desc.level;
    }
    btn.title = desc.title;
    btn.setAttribute('aria-label', desc.aria);
  };

  const updateVisiblePillsForIds = (ids) => {
    const idSet = new Set(ids.map(String));
    for (const btn of document.querySelectorAll(`.${TWEET_PILL_CLASS}`)) {
      const tid = btn.dataset.sgTweetId;
      if (tid && idSet.has(tid)) {
        const art = btn.closest(ARTICLE);
        applyPillElement(btn, tid, art ? articleMeta.get(art) : null);
      }
    }
  };

  const visibleObserver = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        const meta = articleMeta.get(entry.target);
        if (!meta || !isEligibleText(meta.text)) continue;
        enqueueTweetForScoring(meta);
        const btn = entry.target.querySelector(`:scope .${TWEET_PILL_CLASS}`);
        if (btn && btn.closest(ARTICLE) === entry.target && btn.dataset.sgTweetId === meta.id) {
          applyPillElement(btn, meta.id, meta);
        }
      }
    },
    { rootMargin: '300px 0px' },
  );

  const ensureTweetPill = (article) => {
    const domTweet = extractTweetFromArticle(article);
    let existing = article.querySelector(`:scope .${TWEET_PILL_CLASS}`);
    if (existing && existing.closest(ARTICLE) !== article) existing = null;

    if (!domTweet?.id) {
      existing?.remove();
      return;
    }

    const rich = richTweetsById.get(domTweet.id);
    const tweet = mergeTweetWithRich(domTweet, rich);

    const cached = scoredById.get(tweet.id);
    const stalePreview = needsFullRescore(cached, tweet);
    const eligible = cached && !stalePreview ? !!cached.scorable : isEligibleText(tweet.text);

    articleMeta.set(article, tweet);
    // Only send scorable posts to the server; too-short posts quietly display the muted circle-minus icon.
    if (eligible && (!cached || stalePreview) && autoScoreEnabled && !failedIds.has(tweet.id)) {
      if (stalePreview) {
        visibleObserver.unobserve(article);
      }
      visibleObserver.observe(article);
    }

    if (existing) {
      if (existing.dataset.sgTweetId !== tweet.id || existing.dataset.sgHandle !== tweet.handle) {
        existing.dataset.sgTweetId = tweet.id;
        existing.dataset.sgHandle = tweet.handle;
      }
      applyPillElement(existing, tweet.id, tweet);
      return;
    }

    const caret = article.querySelector('[data-testid="caret"]');
    const caretOwn = caret && caret.closest(ARTICLE) === article ? caret : null;
    if (!caretOwn?.parentElement) return;

    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = TWEET_PILL_CLASS;
    btn.dataset.sgTweetId = tweet.id;
    btn.dataset.sgHandle = tweet.handle;
    btn.setAttribute('aria-haspopup', 'dialog');
    btn.setAttribute('aria-expanded', 'false');
    applyPillElement(btn, tweet.id, tweet);

    btn.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      e.stopImmediatePropagation();

      const tid = btn.dataset.sgTweetId;
      const handle = btn.dataset.sgHandle;
      if (!tid) return;

      const meta = articleMeta.get(article) || richTweetsById.get(tid) || tweet;
      toggleReport(article, btn, tid, handle, meta);
    });

    const container = caretOwn.parentElement;
    const parentStyle = container.parentElement ? getComputedStyle(container.parentElement) : null;
    const parentIsRow =
      parentStyle && parentStyle.display.includes('flex') && parentStyle.flexDirection === 'row';
    const host = container.childElementCount === 1 && parentIsRow ? container.parentElement : container;
    const refNode = host === container ? caretOwn : container;
    host.insertBefore(btn, refNode);
  };

  // ---- Inline Native Profile Augmentation Card ----

  const hydrateAuthorHistory = async (handle) => {
    const lower = cleanHandle(handle).toLowerCase();
    if (!lower || hydratedHandles.has(lower)) return;
    hydratedHandles.add(lower);
    const res = await sendBg({ type: 'spamgram-get-author-tweets', handle });
    if (res?.ok && Array.isArray(res.tweets) && res.tweets.length > 0) {
      for (const rec of res.tweets) recordScoredTweet(rec);
      renderProfileCard();
      refreshReport();
    }
  };

  const scrapeProfileDomFallback = (handle) => {
    const lower = cleanHandle(handle).toLowerCase();
    const root = document.getElementById('react-root');
    if (!root) return;
    for (const article of root.querySelectorAll(ARTICLE)) {
      const t = extractTweetFromArticle(article);
      if (!t || t.is_retweet) continue;
      if (t.handle.toLowerCase() !== lower) continue;
      enqueueTweetForScoring(t);
    }
  };

  const findProfileInsertionPoint = () => {
    const primary = document.querySelector('[data-testid="primaryColumn"]');
    if (!primary) return null;
    const tabNav = primary.querySelector('nav[aria-label="Profile timelines"], nav[role="navigation"]');
    if (tabNav && tabNav.querySelector('[role="tab"]')) {
      return { parent: tabNav.parentElement, before: tabNav };
    }
    const tablist = primary.querySelector('[role="tablist"]');
    if (tablist?.parentElement) {
      return { parent: tablist.parentElement, before: tablist };
    }
    return null;
  };

  const profileSummary = (summary, detail) => {
    const [level, title] = {
      high_ai: ['bot', 'High-confidence AI'],
      likely_ai: ['bot', 'Likely AI'],
      mixed: ['mixed', 'Mixed signals'],
      human: ['human', 'Likely human'],
    }[summary.verdict_level];
    return reportResult(level, title, detail, { score: summary.user_ai_score, scoreLabel: 'Avg. AI score' });
  };

  const profilePreview = (handle) => {
    const unavailable = unavailableByHandle.get(handle.toLowerCase());
    if (unavailable) return reportResult('error', 'SpamGram', esc(unavailable.message || 'Account unavailable'));
    const summary = summarizeScoredTweets(getAuthorScoredList(handle), 'all');
    const pending = countPendingForHandle(handle);
    if (!summary.scorable_count) {
      if (pending) return reportResult('loading', 'SpamGram', `Scoring ${pending} post${pending === 1 ? '' : 's'}…`);
      return reportResult('too_short', 'SpamGram', serverOffline ? 'Scoring unavailable' : 'No posts scored yet');
    }
    const counts = [];
    if (summary.posts_count) counts.push(`${summary.posts_count} post${summary.posts_count === 1 ? '' : 's'}`);
    if (summary.replies_count) counts.push(`${summary.replies_count} ${summary.replies_count === 1 ? 'reply' : 'replies'}`);
    return profileSummary(summary, `SpamGram · <span class="sg-counts">${counts.join(', ')}</span><span class="sg-count-total">${summary.scorable_count} scored</span>`);
  };

  const renderProfileCard = () => {
    const route = parseProfileRoute();
    let card = document.getElementById(PROFILE_CARD_ID);
    if (!route) {
      card?.remove();
      return;
    }
    const { handle } = route;
    hydrateAuthorHistory(handle);
    const mount = findProfileInsertionPoint();
    if (!mount) return;
    if (!card) {
      card = document.createElement('button');
      card.type = 'button';
      card.id = PROFILE_CARD_ID;
      card.setAttribute('aria-haspopup', 'dialog');
      card.addEventListener('click', (event) => {
        event.preventDefault();
        event.stopPropagation();
        openPopover(card.dataset.sgHandle);
      });
    }
    if (card.parentElement !== mount.parent || card.nextElementSibling !== mount.before) {
      mount.parent.insertBefore(card, mount.before);
    }
    if (card.dataset.sgHandle !== handle) card.dataset.sgHandle = handle;
    const theme = detectXThemeMode();
    if (card.style.colorScheme !== theme) card.style.colorScheme = theme;
    const { level, html } = profilePreview(handle);
    if (card.dataset.level !== level) card.dataset.level = level;
    // The feed observer watches childList. Replacing unchanged content would schedule scans forever.
    if (popoverState.open && handle !== popoverState.handle) closePopover();
    if (card._sgPreview !== html) {
      if (popoverState.open) schedulePopoverUpdate();
      card._sgPreview = html;
      card.innerHTML = `${html}
        <svg class="sg-chevron" viewBox="0 0 24 24" fill="none" stroke="currentColor"
          stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <path d="m9 5 7 7-7 7"/>
        </svg>`;
    }
  };

  // ---- Shareable Score Card PNG ----

  const renderScoreCardCanvas = ({ handle, profile, summary }) => {
    const W = 960;
    const H = 500;
    const canvas = document.createElement('canvas');
    canvas.width = W;
    canvas.height = H;
    const ctx = canvas.getContext('2d');

    ctx.fillStyle = '#111418';
    ctx.fillRect(0, 0, W, H);

    ctx.strokeStyle = 'rgba(255,255,255,0.12)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.roundRect(20, 20, W - 40, H - 40, 28);
    ctx.stroke();

    const palette = {
      high_ai: { bg: 'rgba(255, 84, 0, 0.20)', text: '#ff7a45' },
      likely_ai: { bg: 'rgba(209, 122, 1, 0.22)', text: '#fbbf24' },
      mixed: { bg: 'rgba(255, 213, 98, 0.18)', text: '#ffd562' },
      human: { bg: 'rgba(47, 138, 82, 0.22)', text: '#4ade80' },
      insufficient: { bg: 'rgba(139, 152, 165, 0.18)', text: '#cbd5e1' },
    };
    const level = summary?.verdict_level || 'insufficient';
    const colors = palette[level] || palette.insufficient;

    ctx.fillStyle = '#ff5400';
    ctx.beginPath();
    ctx.arc(64, 68, 9, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = '#e7e9ea';
    ctx.font = '700 22px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif';
    ctx.fillText('SpamGram AI Estimate', 86, 76);

    ctx.fillStyle = '#8b98a5';
    ctx.font = '500 18px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif';
    const dateLabel = new Date().toLocaleDateString(undefined, { month: 'short', day: 'numeric', year: 'numeric' });
    ctx.fillText(dateLabel, W - 56 - ctx.measureText(dateLabel).width, 75);

    const displayName = (profile?.name || `@${handle}`).slice(0, 34);
    ctx.fillStyle = '#ffffff';
    ctx.font = '800 38px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif';
    ctx.fillText(displayName, 56, 150);

    ctx.fillStyle = '#8b98a5';
    ctx.font = '500 24px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif';
    ctx.fillText(`@${handle}`, 56, 186);

    ctx.fillStyle = '#191d23';
    ctx.beginPath();
    ctx.roundRect(56, 218, W - 112, 182, 22);
    ctx.fill();
    ctx.strokeStyle = 'rgba(255,255,255,0.10)';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    const scoreText = summary?.user_ai_score != null ? `${summary.user_ai_score}%` : '—';
    ctx.fillStyle = colors.text;
    ctx.font = '800 84px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif';
    ctx.fillText(scoreText, 88, 326);

    const scoreWidth = Math.max(210, ctx.measureText(scoreText).width + 36);
    const rx = 88 + scoreWidth;

    const verdict = String(summary?.verdict || 'Insufficient').toUpperCase();
    ctx.font = '800 18px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif';
    const vw = ctx.measureText(verdict).width + 32;
    ctx.fillStyle = colors.bg;
    ctx.beginPath();
    ctx.roundRect(rx, 250, vw, 36, 18);
    ctx.fill();
    ctx.fillStyle = colors.text;
    ctx.fillText(verdict, rx + 16, 274);

    const flagged = summary?.flagged_count ?? 0;
    const uncertain = summary?.uncertain_count ?? 0;
    const human = summary?.human_count ?? 0;
    const scorable = summary?.scorable_count ?? 0;
    const postsCount = summary?.posts_count ?? 0;
    const repliesCount = summary?.replies_count ?? 0;
    const cardNoun =
      postsCount > 0 && repliesCount > 0
        ? 'posts & replies'
        : postsCount > 0
          ? scorable === 1
            ? 'post'
            : 'posts'
          : scorable === 1
            ? 'reply'
            : 'replies';
    ctx.fillStyle = '#e7e9ea';
    ctx.font = '700 26px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif';
    ctx.fillText(
      scorable > 0 ? `${scorable} ${cardNoun} scored` : 'Not enough scorable text',
      rx,
      324,
    );

    const cardSubParts = ['Avg. AI score'];
    if (flagged > 0) cardSubParts.push(`${flagged} AI`);
    if (uncertain > 0) cardSubParts.push(`${uncertain} uncertain`);
    if (human > 0) cardSubParts.push(`${human} human`);
    ctx.fillStyle = '#8b98a5';
    ctx.font = '500 19px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif';
    ctx.fillText(scorable > 0 ? cardSubParts.join('  ·  ') : '', rx, 356);

    const barX = 88;
    const barY = 374;
    const barW = W - 176;
    const barH = 12;
    ctx.save();
    ctx.beginPath();
    ctx.roundRect(barX, barY, barW, barH, 6);
    ctx.fillStyle = 'rgba(255,255,255,0.10)';
    ctx.fill();
    ctx.clip();

    if (scorable > 0 && summary?.user_ai_score != null) {
      const aiPct = Math.max(0, Math.min(100, Number(summary.user_ai_score) || 0));
      const aiW = (aiPct / 100) * barW;
      const gap = aiPct > 0 && aiPct < 100 ? 3 : 0;
      if (aiPct > 0) {
        ctx.fillStyle = '#e0532a';
        ctx.fillRect(barX, barY, Math.max(4, aiW - gap / 2), barH);
      }
      if (aiPct < 100) {
        ctx.fillStyle = '#2f8a52';
        ctx.fillRect(barX + aiW + gap / 2, barY, Math.max(0, barW - aiW - gap / 2), barH);
      }
    }
    ctx.restore();

    ctx.fillStyle = '#71767b';
    ctx.font = '500 16px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif';
    ctx.fillText('Statistical estimate on a sample of recent public text — not definitive proof of automation.', 56, 448);

    return canvas;
  };

  const copyScoreCard = async (handle, summary) => {
    const profile = mergeProfile(profilesByHandle.get(handle.toLowerCase()), extractDomProfileFromHeader(handle));
    const canvas = renderScoreCardCanvas({ handle, profile, summary });
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/png'));
    if (!blob) return;

    let status = 'Saved PNG';
    try {
      if (navigator.clipboard?.write && typeof ClipboardItem !== 'undefined') {
        await navigator.clipboard.write([new ClipboardItem({ 'image/png': blob })]);
        status = 'Copied PNG';
      } else {
        throw new Error('Clipboard unavailable');
      }
    } catch {
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `spamgram-${handle}.png`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    }
    if (!popoverState.open || popoverState.handle !== handle || popoverState.subset !== summary.subset) return;
    popoverState.copyStatus = status;
    renderPopover();
    setTimeout(() => {
      if (popoverState.copyStatus === status) {
        popoverState.copyStatus = null;
        if (popoverState.open) renderPopover();
      }
    }, 2200);
  };

  // ---- Profile breakdown ----

  const openPopover = (handle) => {
    closeReport();
    popoverState.open = true;
    popoverState.handle = handle;
    popoverState.subset = 'all';
    popoverState.copyStatus = null;
    popoverEl = document.createElement('dialog');
    popoverEl.id = POPOVER_ID;
    popoverEl.style.colorScheme = detectXThemeMode();
    popoverEl.setAttribute('aria-label', `SpamGram results for @${handle}`);
    popoverEl.addEventListener('cancel', (e) => {
      e.preventDefault();
      closePopover();
    });
    popoverEl.addEventListener('click', (e) => {
      if (e.target === popoverEl || e.target.closest('[data-sg-close]')) {
        closePopover();
        return;
      }
      const tab = e.target.closest('[data-sg-subset]');
      if (tab) {
        if (tab.dataset.sgSubset !== popoverState.subset) {
          popoverState.subset = tab.dataset.sgSubset;
          popoverState.copyStatus = null;
          renderPopover(true);
        }
        return;
      }
      if (e.target.closest('[data-sg-copy-card]')) {
        const subset = popoverState.subset;
        const tweets = getAuthorScoredList(handle).filter(t => subset === 'all' || (subset === 'replies') === !!t.is_reply);
        copyScoreCard(handle, summarizeScoredTweets(tweets, subset));
        return;
      }
      if (e.target.closest('[data-sg-switch-replies]')) {
        const tab = document.querySelector(`a[href="/${CSS.escape(handle)}/with_replies"][role="tab"]`);
        closePopover();
        if (tab) {
          e.preventDefault();
          tab.click();
        }
        return;
      }
      const toggle = e.target.closest('[data-sg-expand]');
      if (toggle) toggle.setAttribute('aria-expanded', String(toggle.getAttribute('aria-expanded') !== 'true'));
    });
    document.body.append(popoverEl);
    renderPopover();
    popoverEl.showModal();
  };

  const closePopover = () => {
    if (!popoverState.open) return;
    popoverState.open = false;
    popoverEl.close();
    popoverEl.remove();
    popoverEl = null;
  };

  const formatShortDate = (iso) => {
    if (!iso) return '';
    try {
      const d = new Date(iso);
      const diffMs = Date.now() - d.getTime();
      const mins = Math.floor(diffMs / 60000);
      if (mins < 60) return `${Math.max(1, mins)}m`;
      const hrs = Math.floor(mins / 60);
      if (hrs < 24) return `${hrs}h`;
      const days = Math.floor(hrs / 24);
      if (days < 30) return `${days}d`;
      return d.toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
    } catch {
      return '';
    }
  };

  const renderTweetRow = (t) => {
    const tier = classifyTweetTier(t);
    const title = { bot: 'Likely AI', human: 'Likely human', uncertain: 'Uncertain' }[tier];
    const kind = t.is_article
      ? t.is_article_preview
        ? 'Article preview'
        : 'Article'
      : t.is_reply
        ? t.reply_to
          ? `Reply to @${esc(t.reply_to)}`
          : 'Reply'
        : 'Post';
    const date = formatShortDate(t.created_at);
    const link = t.url
      ? `<a class="sg-ext" href="${esc(t.url)}" target="_blank" rel="noopener noreferrer" aria-label="Open on X" title="Open on X">↗</a>`
      : '';
    const parent = t.parent_text
      ? `<span class="sg-parent">In reply to · ${esc(t.parent_text.slice(0, 220))}</span>` : '';
    return `<div class="sg-item" data-level="${tier}">
      <div class="sg-item-top">
        ${ICONS[tier]}<strong>${title}</strong>
        <span>${kind}${date ? ` · ${esc(date)}` : ''}</span>
        <b>${calibratedTweetAiPct(t.aligned_score)}% AI</b>${link}
      </div>
      <button type="button" data-sg-expand="${esc(t.id)}" aria-expanded="false">
        <span class="sg-item-text">${esc(t.cleaned_text || t.raw_text || '')}</span>${parent}
      </button>
    </div>`;
  };

  let popoverUpdatePending = false;
  const schedulePopoverUpdate = () => {
    if (popoverUpdatePending) return;
    popoverUpdatePending = true;
    requestAnimationFrame(() => {
      popoverUpdatePending = false;
      renderPopover();
    });
  };

  const renderPopover = (resetList = false) => {
    if (!popoverState.open) return;
    const el = popoverEl;
    const { handle, subset } = popoverState;
    const all = getAuthorScoredList(handle);
    const groups = { all, posts: all.filter(t => !t.is_reply), replies: all.filter(t => t.is_reply) };
    const active = groups[subset].length ? subset : 'all';
    popoverState.subset = active;
    const tweets = groups[active];
    const summary = summarizeScoredTweets(tweets, active);
    const tabs = groups.posts.length && groups.replies.length
      ? `<div class="sg-checkers" role="group" aria-label="Filter results">
          ${Object.entries({ all: 'All', posts: 'Posts', replies: 'Replies' }).map(([key, label]) =>
            `<button type="button" data-sg-subset="${key}" aria-pressed="${active === key}"><span>${label} (${groups[key].length})</span></button>`
          ).join('')}
        </div>` : '';
    const preview = tweets.length
      ? profileSummary(summary, `${summary.flagged_count} AI · ${summary.uncertain_count} uncertain · ${summary.human_count} human`)
      : profilePreview(handle);
    const showReplies = !groups.replies.length && parseProfileRoute()?.tab === 'posts' && !seenProfileTabs.get(handle.toLowerCase())?.has('replies');
    const html = `<div class="sg-profile-panel">
      <div class="sg-pop-head">
        <button type="button" class="sg-inline-close" data-sg-close aria-label="Close" title="Close (Esc)">
          <svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M5 5l14 14M19 5 5 19"/></svg>
        </button>
        <strong>@${esc(handle)}</strong>
        ${tweets.length ? `<button type="button" data-sg-copy-card title="Copy score card as PNG">${esc(popoverState.copyStatus || 'Copy card')}</button>` : ''}
      </div>
      ${tabs}
      <div class="sg-result" data-level="${preview.level}">${preview.html}</div>
      <div class="sg-list">
        ${showReplies ? `<a data-sg-switch-replies href="/${esc(handle)}/with_replies">Open Replies to include recent replies →</a>` : ''}
        ${tweets.map(renderTweetRow).join('')}
      </div>
    </div>`;
    if (el._sgHtml === html) return;
    el._sgHtml = html;
    // Anchor to the first visible post so prepending new results doesn't move the reader.
    const list = el.querySelector('.sg-list');
    const scroll = resetList ? 0 : list?.scrollTop || 0;
    const top = scroll && list.getBoundingClientRect().top;
    const anchor = scroll && [...list.querySelectorAll('.sg-item')].find(row => row.getBoundingClientRect().bottom > top);
    const anchorId = anchor && anchor.querySelector('[data-sg-expand]').dataset.sgExpand;
    const offset = anchor && anchor.getBoundingClientRect().top - top;
    const expanded = resetList ? [] : [...el.querySelectorAll('[data-sg-expand][aria-expanded="true"]')];
    const focused = el.contains(document.activeElement) ? document.activeElement : null;
    el.innerHTML = html;
    for (const row of expanded) {
      el.querySelector(`[data-sg-expand="${CSS.escape(row.dataset.sgExpand)}"]`)?.setAttribute('aria-expanded', 'true');
    }
    if (scroll) {
      const newList = el.querySelector('.sg-list');
      const row = anchorId && newList.querySelector(`[data-sg-expand="${CSS.escape(anchorId)}"]`)?.closest('.sg-item');
      newList.scrollTop = row ? row.getBoundingClientRect().top - newList.getBoundingClientRect().top - offset : scroll;
    }
    if (focused) {
      const attr = ['data-sg-close', 'data-sg-subset', 'data-sg-copy-card', 'data-sg-expand'].find(a => focused.hasAttribute(a));
      if (attr) el.querySelector(`[${attr}="${CSS.escape(focused.getAttribute(attr))}"]`)?.focus({ preventScroll: true });
    }
  };

  // ---- Page scanning & lifecycle ----

  let scanScheduled = false;
  const scanPage = () => {
    scanScheduled = false;
    const root = document.getElementById('react-root');
    if (!root) return;
    for (const article of root.querySelectorAll(ARTICLE)) {
      ensureTweetPill(article);
    }
    if (report) refreshReport();
    const route = parseProfileRoute();
    if (route?.handle) {
      renderProfileCard();
      if (getAuthorScoredList(route.handle).length === 0 && countPendingForHandle(route.handle) === 0) {
        scrapeProfileDomFallback(route.handle);
      }
    } else {
      document.getElementById(PROFILE_CARD_ID)?.remove();
    }
  };

  const scheduleScan = () => {
    if (scanScheduled) return;
    scanScheduled = true;
    requestAnimationFrame(scanPage);
  };

  document.addEventListener('pointerdown', (event) => {
    if (report && !report.el.contains(event.target) && !report.btn.contains(event.target)) closeReport();
  }, true);

  window.addEventListener(
    'keydown',
    (event) => {
      if (event.key === 'Escape') {
        if (popoverState.open) {
          event.preventDefault();
          event.stopImmediatePropagation();
          closePopover();
        } else if (report) {
          event.preventDefault();
          event.stopImmediatePropagation();
          closeReport({ restoreFocus: true });
        }
      }
    },
    true,
  );

  chrome.storage.onChanged.addListener((changes, area) => {
    if (area === 'local' && changes.sgAutoScore) {
      autoScoreEnabled = changes.sgAutoScore.newValue !== false;
      scheduleScan();
    }
    if (area === 'local' && changes.sgPangramApiKey) {
      const nextKey = typeof changes.sgPangramApiKey.newValue === 'string'
        ? changes.sgPangramApiKey.newValue.trim()
        : '';
      hasPangramKey = nextKey.length > 0;
      for (const [tid, st] of pangramById.entries()) {
        if (st?.missingKey) pangramById.delete(tid);
      }
      if (report) refreshReport();
    }
    if ((area === 'session' || area === 'local') && changes.sgTweets) {
      const next = changes.sgTweets.newValue;
      if (!next) {
        scoredById.clear();
        scoredByHandle.clear();
        hydratedHandles.clear();
        scheduleScan();
      } else {
        for (const rec of Object.values(next)) recordScoredTweet(rec);
        scheduleScan();
      }
    }
  });

  const boot = async () => {
    try {
      const cfg = await sendBg({ type: 'spamgram-config' });
      if (cfg?.ok) {
        autoScoreEnabled = cfg.autoScore !== false;
        if (typeof cfg.hasPangramKey === 'boolean') hasPangramKey = cfg.hasPangramKey;
      }
      const cached = await sendBg({ type: 'spamgram-get-cached-tweets' });
      if (cached?.ok && cached.results) {
        for (const rec of Object.values(cached.results)) recordScoredTweet(rec);
      }
    } catch {
      // ignore
    }

    scanPage();

    const root = document.getElementById('react-root') || document.body;
    new MutationObserver(scheduleScan).observe(root, { childList: true, subtree: true });

    let lastHref = location.href;
    const onRouteChange = () => {
      if (location.href === lastHref) return;
      lastHref = location.href;
      closePopover();
      closeReport();
      scheduleScan();
    };
    window.addEventListener('popstate', onRouteChange);
    setInterval(onRouteChange, 400);
  };

  if (document.body) boot();
  else document.addEventListener('DOMContentLoaded', boot, { once: true });
})();
