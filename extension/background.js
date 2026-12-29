// SpamGram background service worker.
// Handles batched scoring of public X posts against the SpamGram HTTPS inference server,
// maintains a session-scoped cache of scored posts, and optionally proxies user-initiated
// Pangram checks using the user's own client-side Pangram API key.
const DEFAULT_API_BASE = 'https://spamgram-production.up.railway.app';
const MAX_TWEET_CACHE = 1500;
const CACHE_VERSION = 4;

// Allow content scripts on x.com to read session-scoped score updates.
chrome.storage.session?.setAccessLevel?.({ accessLevel: 'TRUSTED_AND_UNTRUSTED_CONTEXTS' }).catch(() => {});

const sessionStore = () => chrome.storage.session ?? chrome.storage.local;

let tweetCache = new Map(); // tweetId -> scoredTweet
let cacheHydrated = false;
let persistTimer = null;
const inflightById = new Map(); // `${tweetId}:${'p'|'f'}` -> Promise<scoredTweet | null>

const inflightKeyFor = (id, item) => `${id}:${item?.is_article_preview ? 'p' : 'f'}`;

const recTextLen = (rec) => {
  if (!rec) return 0;
  if (Number.isFinite(rec.raw_text_len)) return rec.raw_text_len;
  return String(rec.raw_text || rec.cleaned_text || '').length;
};

const needsCacheUpgrade = (cached, incomingItem) => {
  if (!cached || !incomingItem?.text) return false;
  const incLen = String(incomingItem.text).length;
  const cachedLen = recTextLen(cached);
  if (incomingItem.is_article && !incomingItem.is_article_preview) {
    if (cached.is_article_preview || !cached.scorable) return true;
    if (incLen > Math.max(cachedLen * 2, cachedLen + 300)) return true;
  }
  if (!cached.scorable && incLen > cachedLen) return true;
  return false;
};

const shouldStoreScoredRecord = (existing, next) => {
  if (!existing) return true;
  if (!next) return false;
  const oldIsFullArt = !!existing.is_article && !existing.is_article_preview;
  const newIsPreview = !!next.is_article_preview;
  if (oldIsFullArt && newIsPreview) return false;
  if (next.is_article && !next.is_article_preview && existing.is_article_preview) return true;
  if (existing.scorable && !next.scorable) return false;
  if (!existing.scorable && next.scorable) return true;
  const oldLen = recTextLen(existing);
  const newLen = recTextLen(next);
  if (oldLen > 0 && newLen > 0 && oldLen > Math.max(newLen * 2, newLen + 300)) return false;
  return true;
};

const hydrateCache = async () => {
  if (cacheHydrated) return;
  cacheHydrated = true;
  try {
    const { sgTweets = {}, sgCacheVersion = 0 } = await sessionStore().get(['sgTweets', 'sgCacheVersion']);
    if (sgCacheVersion !== CACHE_VERSION) {
      await sessionStore().set({ sgTweets: {}, sgCacheVersion: CACHE_VERSION });
      return;
    }
    for (const [id, rec] of Object.entries(sgTweets)) {
      if (rec && id) tweetCache.set(String(id), rec);
    }
  } catch {
    // ignore
  }
};

const schedulePersistCache = () => {
  if (persistTimer) return;
  persistTimer = setTimeout(async () => {
    persistTimer = null;
    try {
      if (tweetCache.size > MAX_TWEET_CACHE) {
        const sorted = [...tweetCache.entries()].sort((a, b) => (a[1]?.scoredAt ?? 0) - (b[1]?.scoredAt ?? 0));
        const toDrop = sorted.length - MAX_TWEET_CACHE;
        for (let i = 0; i < toDrop; i++) tweetCache.delete(sorted[i][0]);
      }
      await sessionStore().set({
        sgTweets: Object.fromEntries(tweetCache.entries()),
        sgCacheVersion: CACHE_VERSION,
      });
    } catch {
      // ignore
    }
  }, 400);
};

const getPangramApiKey = async () => {
  try {
    const stored = await chrome.storage.local.get('sgPangramApiKey');
    const key = typeof stored?.sgPangramApiKey === 'string' ? stored.sgPangramApiKey.trim() : '';
    return key;
  } catch {
    return '';
  }
};

const callSpamGram = async (path, options = {}) => {
  const base = DEFAULT_API_BASE;
  try {
    const resp = await fetch(`${base}${path}`, {
      ...options,
      headers: {
        'Content-Type': 'application/json',
        'X-SpamGram-Client': 'extension',
        ...(options.headers ?? {}),
      },
    });
    const text = await resp.text();
    let json = null;
    try {
      json = JSON.parse(text);
    } catch {
      json = { raw: text };
    }
    if (!resp.ok) {
      return { ok: false, status: resp.status, error: json?.error || `Server error (${resp.status})`, apiBase: base };
    }
    return { ok: true, data: json, apiBase: base };
  } catch (err) {
    return {
      ok: false,
      offline: true,
      apiBase: base,
      error: 'Could not reach the SpamGram server.',
      detail: String(err?.message ?? err),
    };
  }
};

// Strictly minimize fields transmitted to the scoring server.
const toMinimalScorePayloadItem = (item) => ({
  id: String(item.id || '').trim(),
  handle: String(item.handle || '').replace(/^@/, '').trim(),
  text: String(item.text || ''),
  created_at: item.created_at ?? null,
  is_reply: !!item.is_reply,
  is_article: !!item.is_article,
  is_article_preview: !!item.is_article_preview,
  article_title: item.article_title ?? null,
});

const scoreTweetBatch = async (items) => {
  await hydrateCache();
  if (!Array.isArray(items) || items.length === 0) {
    return { ok: true, results: {} };
  }

  const results = {};
  const toWait = [];
  const toFetch = [];
  const toFetchById = new Map();

  for (const item of items) {
    const id = String(item?.id || '').trim();
    if (!id) continue;
    const cached = tweetCache.get(id);
    if (cached && !needsCacheUpgrade(cached, item)) {
      results[id] = cached;
      continue;
    }
    const ikey = inflightKeyFor(id, item);
    if (inflightById.has(ikey)) {
      toWait.push([id, inflightById.get(ikey)]);
      continue;
    }
    if (!item.text) continue;
    const existingIdx = toFetchById.get(id);
    if (existingIdx !== undefined) {
      const prev = toFetch[existingIdx];
      const prevFull = !!prev.is_article && !prev.is_article_preview;
      const nextFull = !!item.is_article && !item.is_article_preview;
      if ((nextFull && prev.is_article_preview) || (!prevFull && String(item.text).length > String(prev.text || '').length)) {
        toFetch[existingIdx] = { ...item, id };
      }
      continue;
    }
    toFetchById.set(id, toFetch.length);
    toFetch.push({ ...item, id });
  }

  let latencyMs = null;
  let model = null;
  let cacheHits = 0;
  let cacheMisses = 0;
  let fetchError = null;

  if (toFetch.length > 0) {
    const resolvers = new Map();
    const fetchKeys = toFetch.map((item) => inflightKeyFor(item.id, item));
    for (let i = 0; i < toFetch.length; i++) {
      const ikey = fetchKeys[i];
      let resFn;
      const p = new Promise((r) => {
        resFn = r;
      });
      inflightById.set(ikey, p);
      resolvers.set(ikey, resFn);
    }

    try {
      const payload = { items: toFetch.map(toMinimalScorePayloadItem) };
      const resp = await callSpamGram('/v1/score', {
        method: 'POST',
        body: JSON.stringify(payload),
      });

      if (resp.ok && Array.isArray(resp.data?.results)) {
        latencyMs = resp.data.latency_ms ?? null;
        model = resp.data.model ?? null;
        cacheHits = resp.data.cache_hits ?? 0;
        cacheMisses = resp.data.cache_misses ?? 0;
        const now = Date.now();
        for (let i = 0; i < toFetch.length; i++) {
          const src = toFetch[i];
          const ikey = fetchKeys[i];
          const sc = resp.data.results[i];
          if (!sc) {
            resolvers.get(ikey)?.(null);
            continue;
          }
          const rawText = sc.raw_text ?? src.text ?? '';
          const rec = {
            id: src.id,
            handle: String(src.handle || sc.handle || '').replace(/^@/, '').trim(),
            url: src.url || sc.url || (src.handle ? `https://x.com/${src.handle}/status/${src.id}` : null),
            created_at: src.created_at ?? sc.created_at ?? null,
            is_reply: !!(src.is_reply ?? sc.is_reply),
            is_article: !!(src.is_article ?? sc.is_article),
            is_article_preview: !!(src.is_article_preview ?? sc.is_article_preview),
            article_id: src.article_id ?? sc.article_id ?? null,
            article_title: src.article_title ?? sc.article_title ?? null,
            reply_to: src.reply_to ?? null,
            parent_text: src.parent_text ?? null,
            raw_text: rawText,
            raw_text_len: String(rawText).length,
            cleaned_text: sc.cleaned_text ?? src.text ?? '',
            word_count: sc.word_count ?? 0,
            token_count: sc.token_count ?? 0,
            scorable: !!sc.scorable,
            tweet_label: sc.tweet_label ?? 'too_short',
            tweet_ai_pct: sc.tweet_ai_pct ?? null,
            aligned_score: sc.aligned_score ?? null,
            doc_ai_logit: sc.doc_ai_logit ?? null,
            span_peak_logit: sc.span_peak_logit ?? null,
            pred_strict: sc.pred_strict ?? 0,
            pred_default: sc.pred_default ?? 0,
            pred_alt: sc.pred_alt ?? 0,
            pred_caution: sc.pred_caution ?? 0,
            highlights: Array.isArray(sc.highlights) ? sc.highlights : [],
            cached: !!sc.cached,
            scoredAt: now,
          };
          const prev = tweetCache.get(src.id);
          if (shouldStoreScoredRecord(prev, rec)) {
            tweetCache.set(src.id, rec);
            results[src.id] = rec;
            resolvers.get(ikey)?.(rec);
          } else {
            results[src.id] = prev;
            resolvers.get(ikey)?.(prev);
          }
        }
        schedulePersistCache();
      } else {
        fetchError = resp.error || 'Scoring request failed.';
        for (const ikey of fetchKeys) resolvers.get(ikey)?.(null);
      }
    } finally {
      for (const ikey of fetchKeys) inflightById.delete(ikey);
    }
  }

  for (const [id, p] of toWait) {
    const rec = await p;
    if (rec && shouldStoreScoredRecord(results[id], rec)) {
      results[id] = rec;
    }
  }

  if (fetchError && Object.keys(results).length === 0) {
    return { ok: false, error: fetchError, results };
  }
  return { ok: true, results, latency_ms: latencyMs, cache_hits: cacheHits, cache_misses: cacheMisses, model };
};

const authorFetchedAt = new Map();
const AUTHOR_FETCH_TTL_MS = 60_000;

const getAuthorTweets = async (handle) => {
  await hydrateCache();
  const lower = String(handle || '').replace(/^@/, '').trim().toLowerCase();
  if (!lower) return [];

  const lastFetched = authorFetchedAt.get(lower) ?? 0;
  if (Date.now() - lastFetched > AUTHOR_FETCH_TTL_MS) {
    authorFetchedAt.set(lower, Date.now());
    const resp = await callSpamGram(`/v1/author?handle=${encodeURIComponent(lower)}&limit=100`, {
      method: 'GET',
    });
    if (resp.ok && Array.isArray(resp.data?.tweets) && resp.data.tweets.length > 0) {
      const now = Date.now();
      let added = false;
      for (const sc of resp.data.tweets) {
        const id = String(sc?.id || '').trim();
        if (!id) continue;
        const h = String(sc.handle || lower).replace(/^@/, '').trim();
        const rawText = sc.raw_text ?? '';
        const cleanedText = sc.cleaned_text ?? '';
        const rawTextLen = String(rawText || cleanedText).length;
        const prev = tweetCache.get(id);
        const candidate = {
          id,
          handle: h,
          url: sc.url || (h ? `https://x.com/${h}/status/${id}` : null),
          created_at: sc.created_at ?? null,
          is_reply: !!sc.is_reply,
          is_article: !!(sc.is_article ?? prev?.is_article),
          is_article_preview:
            sc.is_article_preview != null
              ? !!sc.is_article_preview
              : !!(prev?.is_article_preview && rawTextLen <= Math.max(recTextLen(prev) * 2, recTextLen(prev) + 300)),
          article_id: sc.article_id ?? prev?.article_id ?? null,
          article_title: sc.article_title ?? prev?.article_title ?? null,
          reply_to: prev?.reply_to ?? null,
          parent_text: prev?.parent_text ?? null,
          raw_text: rawText,
          raw_text_len: rawTextLen,
          cleaned_text: cleanedText,
          word_count: sc.word_count ?? 0,
          token_count: sc.token_count ?? 0,
          scorable: !!sc.scorable,
          tweet_label: sc.tweet_label ?? 'too_short',
          tweet_ai_pct: sc.tweet_ai_pct ?? null,
          aligned_score: sc.aligned_score ?? null,
          doc_ai_logit: sc.doc_ai_logit ?? null,
          span_peak_logit: sc.span_peak_logit ?? null,
          pred_strict: sc.pred_strict ?? 0,
          pred_default: sc.pred_default ?? 0,
          pred_alt: sc.pred_alt ?? 0,
          pred_caution: sc.pred_caution ?? 0,
          highlights: Array.isArray(sc.highlights) ? sc.highlights : [],
          cached: true,
          scoredAt: now,
        };
        if (prev) {
          const isStrictlyFuller =
            (prev.is_article_preview && !candidate.is_article_preview && rawTextLen > recTextLen(prev)) ||
            (!prev.scorable && candidate.scorable) ||
            rawTextLen > Math.max(recTextLen(prev) * 2, recTextLen(prev) + 300);
          if (!isStrictlyFuller) continue;
        }
        tweetCache.set(id, candidate);
        added = true;
      }
      if (added) schedulePersistCache();
    }
  }

  const out = [];
  for (const rec of tweetCache.values()) {
    if ((rec.handle || '').toLowerCase() === lower) out.push(rec);
  }
  out.sort((a, b) => {
    try {
      const diff = BigInt(b.id) - BigInt(a.id);
      return diff > 0n ? 1 : diff < 0n ? -1 : 0;
    } catch {
      return String(b.created_at ?? '').localeCompare(String(a.created_at ?? ''));
    }
  });
  return out;
};

const getSessionStats = async () => {
  await hydrateCache();
  const handles = new Set();
  let scorableTweets = 0;
  for (const rec of tweetCache.values()) {
    if (rec.scorable) scorableTweets++;
    if (rec.handle) handles.add(rec.handle.toLowerCase());
  }
  return { tweetsScored: scorableTweets, totalCached: tweetCache.size, accountsSeen: handles.size };
};

const runPangramCheck = async (message) => {
  const apiKey = await getPangramApiKey();
  if (!apiKey) {
    return {
      ok: false,
      missingKey: true,
      error: 'Add your Pangram API key in the SpamGram extension popup to run a Pangram check.',
    };
  }
  return callSpamGram('/v1/pangram', {
    method: 'POST',
    headers: {
      'X-SpamGram-Check': 'pangram',
      'X-Pangram-Api-Key': apiKey,
    },
    body: JSON.stringify({ id: message.id, cleaned_text: message.cleaned_text }),
  });
};

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (!message || typeof message !== 'object') return false;

  if (message.type === 'spamgram-health') {
    callSpamGram('/health', { method: 'GET' }).then(sendResponse);
    return true;
  }

  if (message.type === 'spamgram-config') {
    Promise.all([chrome.storage.local.get(['sgAutoScore', 'sgPangramApiKey'])]).then(([stored]) => {
      const autoScore = stored?.sgAutoScore !== false; // default ON
      const hasPangramKey =
        typeof stored?.sgPangramApiKey === 'string' && stored.sgPangramApiKey.trim().length > 0;
      sendResponse({
        ok: true,
        apiBase: DEFAULT_API_BASE,
        privacyUrl: `${DEFAULT_API_BASE}/privacy`,
        autoScore,
        hasPangramKey,
      });
    });
    return true;
  }

  if (message.type === 'spamgram-pangram') {
    runPangramCheck(message).then(sendResponse);
    return true;
  }

  if (message.type === 'spamgram-score-tweets') {
    scoreTweetBatch(message.items).then(sendResponse);
    return true;
  }

  if (message.type === 'spamgram-get-author-tweets') {
    getAuthorTweets(message.handle).then((tweets) => sendResponse({ ok: true, tweets }));
    return true;
  }

  if (message.type === 'spamgram-get-cached-tweets') {
    hydrateCache().then(() => {
      const ids = Array.isArray(message.ids) ? message.ids : null;
      const results = {};
      if (ids) {
        for (const id of ids) {
          const rec = tweetCache.get(String(id));
          if (rec) results[String(id)] = rec;
        }
      } else {
        for (const [id, rec] of tweetCache.entries()) results[id] = rec;
      }
      sendResponse({ ok: true, results });
    });
    return true;
  }

  if (message.type === 'spamgram-stats') {
    getSessionStats().then((stats) => sendResponse({ ok: true, ...stats }));
    return true;
  }

  if (message.type === 'spamgram-clear-cache') {
    tweetCache.clear();
    authorFetchedAt.clear();
    if (persistTimer) {
      clearTimeout(persistTimer);
      persistTimer = null;
    }
    sessionStore()
      .remove(['sgTweets', 'sgBadges', 'sgPendingAudit'])
      .then(() => sendResponse({ ok: true }))
      .catch(() => sendResponse({ ok: false }));
    return true;
  }

  return false;
});
