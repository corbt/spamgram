const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const readExt = (name) => readFileSync(join(__dirname, '../extension', name), 'utf8');

// ---- Minimal DOM test helper ----

class FakeTextNode {
  constructor(value, parentElement) {
    this.nodeType = 3;
    this.nodeValue = value;
    this.parentElement = parentElement;
  }
}

class FakeElement {
  constructor(tag, attrs = {}, children = []) {
    this.nodeType = 1;
    this.tagName = tag.toUpperCase();
    this.attrs = { ...attrs };
    this.dataset = {};
    this.style = {};
    this.children = [];
    this.childNodes = [];
    this.parentElement = null;
    this.isConnected = true;
    this._listeners = {};
    for (const ch of children) {
      if (typeof ch === 'string') {
        this.childNodes.push(new FakeTextNode(ch, this));
      } else if (ch) {
        ch.parentElement = this;
        this.children.push(ch);
        this.childNodes.push(ch);
      }
    }
  }

  get childElementCount() {
    return this.children.length;
  }

  get textContent() {
    return this.childNodes.map((n) => (n.nodeType === 3 ? n.nodeValue : n.textContent)).join('');
  }

  get innerText() {
    if (this.attrs._innerText !== undefined) return this.attrs._innerText;
    const parts = [];
    for (const n of this.childNodes) {
      if (n.nodeType === 3) {
        parts.push(n.nodeValue);
      } else {
        const sub = n.innerText;
        if (sub) {
          const isBlock = ['DIV', 'P', 'ARTICLE', 'SECTION', 'H1', 'H2', 'LI', 'BLOCKQUOTE'].includes(n.tagName);
          if (isBlock && parts.length > 0 && !parts[parts.length - 1].endsWith('\n')) parts.push('\n');
          parts.push(sub);
          if (isBlock) parts.push('\n');
        }
      }
    }
    return parts.join('').replace(/\n+$/, '');
  }

  getAttribute(name) {
    return Object.prototype.hasOwnProperty.call(this.attrs, name) ? this.attrs[name] : null;
  }

  setAttribute(name, val) {
    this.attrs[name] = String(val);
  }

  removeAttribute(name) {
    delete this.attrs[name];
  }

  matches(selector) {
    return selector
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean)
      .some((sel) => this._matchesSingle(sel));
  }

  _matchesSingle(sel) {
    let rem = sel.replace(/^:scope\s+/, '').trim();
    if (rem.startsWith('.')) {
      const cls = rem.slice(1);
      return String(this.className || '').split(/\s+/).includes(cls);
    }
    const tagMatch = /^([a-zA-Z0-9_-]+)/.exec(rem);
    if (tagMatch) {
      if (this.tagName !== tagMatch[1].toUpperCase()) return false;
      rem = rem.slice(tagMatch[1].length);
    }
    const attrRe = /\[([^\]=*^$]+)(?:([*^$]?=)"([^"]*)")?\]/g;
    let m;
    while ((m = attrRe.exec(rem))) {
      const [, attr, op, val] = m;
      const actual = this.getAttribute(attr);
      if (actual === null) return false;
      if (op === '=' && actual !== val) return false;
      if (op === '*=' && !actual.includes(val)) return false;
      if (op === '^=' && !actual.startsWith(val)) return false;
      if (op === '$=' && !actual.endsWith(val)) return false;
    }
    return true;
  }

  closest(selector) {
    let cur = this;
    while (cur) {
      if (cur.matches(selector)) return cur;
      cur = cur.parentElement;
    }
    return null;
  }

  querySelectorAll(selector) {
    const out = [];
    const walk = (el) => {
      for (const ch of el.children) {
        if (ch.matches(selector)) out.push(ch);
        walk(ch);
      }
    };
    walk(this);
    return out;
  }

  querySelector(selector) {
    return this.querySelectorAll(selector)[0] ?? null;
  }

  insertBefore(newNode, refNode) {
    newNode.parentElement = this;
    const idx = this.children.indexOf(refNode);
    if (idx >= 0) this.children.splice(idx, 0, newNode);
    else this.children.push(newNode);
  }

  addEventListener(type, fn) {
    (this._listeners[type] ||= []).push(fn);
  }

  remove() {
    this.isConnected = false;
  }
}

const el = (tag, attrs, children) => new FakeElement(tag, attrs, children);

function createFakeTreeWalker(root) {
  const nodes = [];
  const walk = (cur) => {
    for (const n of cur.childNodes || []) {
      if (n.nodeType === 3) nodes.push(n);
      else walk(n);
    }
  };
  walk(root);
  let idx = 0;
  return {
    nextNode() {
      return idx < nodes.length ? nodes[idx++] : null;
    },
  };
}

// ---- 1. hook.js tests ----

function loadHook(pathname = '/gao_wenyao/status/2132020084352663977') {
  const posted = [];
  let fetchHandler = null;
  class FakeXHR {
    open(method, url) {
      this._url = url;
    }
    addEventListener(evt, fn) {
      this._onload = fn;
    }
    triggerLoad(payload) {
      this.responseType = 'text';
      this.responseText = JSON.stringify(payload);
      this._onload?.();
    }
  }
  const windowObj = {
    postMessage(msg, origin) {
      posted.push({ msg, origin });
    },
    fetch: (input) => {
      const url = typeof input === 'string' ? input : input?.url;
      return Promise.resolve({
        clone: () => ({
          json: () => Promise.resolve(fetchHandler(url)),
        }),
      });
    },
  };
  const ctx = {
    window: windowObj,
    location: { origin: 'https://x.com', pathname, href: `https://x.com${pathname}` },
    URL,
    XMLHttpRequest: FakeXHR,
  };
  vm.runInNewContext(readExt('hook.js'), ctx);
  return {
    posted,
    FakeXHR,
    async callFetch(url, body) {
      fetchHandler = () => body;
      await windowObj.fetch(url);
      // flush microtasks
      await new Promise((r) => setTimeout(r, 0));
    },
  };
}

test('hook.js extracts full X Article from TweetResultByRestId and skips atomic embed blocks', async () => {
  const hook = loadHook('/gao_wenyao/status/2132020084352663977');
  const body = {
    data: {
      tweetResult: {
        result: {
          __typename: 'TweetWithVisibilityResults',
          tweet: {
            rest_id: '2132020084352663977',
            core: {
              user_results: {
                result: {
                  rest_id: '42',
                  core: { screen_name: 'gao_wenyao', name: 'Gao Wenyao' },
                  legacy: { screen_name: 'gao_wenyao', name: 'Gao Wenyao' },
                },
              },
            },
            legacy: {
              id_str: '2132020084352663977',
              full_text: 'https://t.co/abc123XYZ',
              created_at: 'Fri Dec 11 10:00:00 +0000 2026',
              lang: 'en',
            },
            note_tweet: null,
            article: {
              article_results: {
                result: {
                  rest_id: '9001',
                  title: 'Why Longform Articles Break Naive Scrapers',
                  content_state: {
                    blocks: [
                      { type: 'header-one', text: 'Introduction' },
                      {
                        type: 'unstyled',
                        text: 'Modern social platforms store longform prose inside structured Draft.js content states rather than legacy status text fields.',
                      },
                      {
                        type: 'atomic',
                        text: 'EMBEDDED THIRD PARTY TWEET TEXT THAT MUST NEVER BE SCORED',
                      },
                      {
                        type: 'blockquote',
                        text: 'Skipping atomic blocks prevents embedded tweets and media captions from polluting the authorship score.',
                      },
                      {
                        type: 'unordered-list-item',
                        text: 'Lists, headers, and code blocks are preserved as clean author prose.',
                      },
                    ],
                  },
                },
              },
            },
          },
        },
      },
    },
  };

  await hook.callFetch('https://x.com/i/api/graphql/abc123/TweetResultByRestId?variables=%7B%7D', body);

  assert.equal(hook.posted.length, 1);
  const tweets = hook.posted[0].msg.spamgramTweets;
  assert.equal(tweets.length, 1);
  const t = tweets[0];
  assert.equal(t.id, '2132020084352663977');
  assert.equal(t.handle, 'gao_wenyao');
  assert.equal(t.is_article, true);
  assert.equal(t.is_article_preview, false);
  assert.equal(t.article_id, '9001');
  assert.equal(t.article_title, 'Why Longform Articles Break Naive Scrapers');
  assert.match(t.text, /Why Longform Articles Break Naive Scrapers/);
  assert.match(t.text, /structured Draft\.js content states/);
  assert.match(t.text, /Skipping atomic blocks/);
  assert.doesNotMatch(t.text, /EMBEDDED THIRD PARTY TWEET/);
  assert.doesNotMatch(t.text, /t\.co/);
});

test('hook.js extracts TweetDetail article with plain_text fallback via article.result', async () => {
  const hook = loadHook('/alice/status/555');
  const xhr = new hook.FakeXHR();
  xhr.open('GET', 'https://x.com/i/api/graphql/xyz/TweetDetail?variables=%7B%7D');
  xhr.triggerLoad({
    data: {
      threaded_conversation_with_injections_v2: {
        instructions: [
          {
            entries: [
              {
                content: {
                  itemContent: {
                    tweet_results: {
                      result: {
                        rest_id: '555',
                        core: {
                          user_results: {
                            result: { rest_id: '7', legacy: { screen_name: 'alice', name: 'Alice' } },
                          },
                        },
                        legacy: { id_str: '555', full_text: 'https://t.co/onlylink' },
                        article: {
                          result: {
                            rest_id: '777',
                            title: 'Plain Text Fallback Title',
                            plain_text:
                              'This full article body came through plain_text without Draft.js blocks and should still be marked as a full article.',
                          },
                        },
                      },
                    },
                  },
                },
              },
            ],
          },
        ],
      },
    },
  });

  assert.equal(hook.posted.length, 1);
  const t = hook.posted[0].msg.spamgramTweets[0];
  assert.equal(t.is_article, true);
  assert.equal(t.is_article_preview, false);
  assert.equal(t.article_id, '777');
  assert.match(t.text, /^Plain Text Fallback Title\n\nThis full article body/);
});

test('hook.js intercepts UserOriginalsTimeline and marks preview_text articles as previews', async () => {
  const hook = loadHook('/gao_wenyao');
  const body = {
    data: {
      user: {
        result: {
          timeline: {
            timeline: {
              instructions: [
                {
                  entries: [
                    {
                      content: {
                        itemContent: {
                          tweet_results: {
                            result: {
                              rest_id: '2132020084352663977',
                              core: {
                                user_results: {
                                  result: {
                                    rest_id: '42',
                                    legacy: { screen_name: 'gao_wenyao', name: 'Gao' },
                                  },
                                },
                              },
                              legacy: { id_str: '2132020084352663977', full_text: 'https://t.co/stub' },
                              article: {
                                article_results: {
                                  result: {
                                    rest_id: '9001',
                                    title: 'Timeline Article Title',
                                    preview_text:
                                      'This is a short timeline preview snippet of around forty words shown before the reader opens the full article view on X.',
                                  },
                                },
                              },
                            },
                          },
                        },
                      },
                    },
                  ],
                },
              ],
            },
          },
        },
      },
    },
  };

  await hook.callFetch('https://x.com/i/api/graphql/hash/UserOriginalsTimeline?variables=%7B%7D', body);

  assert.equal(hook.posted.length, 2);
  const tweetsMsg = hook.posted[0].msg.spamgramTweets;
  assert.equal(tweetsMsg.length, 1);
  assert.equal(tweetsMsg[0].is_article, true);
  assert.equal(tweetsMsg[0].is_article_preview, true);
  assert.equal(tweetsMsg[0].article_title, 'Timeline Article Title');
  assert.match(tweetsMsg[0].text, /Timeline Article Title\n\nThis is a short timeline preview/);

  const timelineMsg = hook.posted[1].msg.spamgramUserTimeline;
  assert.equal(timelineMsg.op, 'UserOriginalsTimeline');
  assert.equal(timelineMsg.handle, 'gao_wenyao');
  assert.equal(timelineMsg.tweets.length, 1);
});

// ---- 2. content.js tests ----

function loadContent({ pathname = '/gao_wenyao/status/2132020084352663977', sendMessageImpl } = {}) {
  const bgCalls = [];
  const observed = [];
  const unobserved = [];
  let observerCb = null;
  let messageListener = null;

  class FakeIntersectionObserver {
    constructor(cb) {
      observerCb = cb;
    }
    observe(target) {
      observed.push(target);
    }
    unobserve(target) {
      unobserved.push(target);
    }
  }

  class FakeRange {
    setStart(node, offset) {
      this.startContainer = node;
      this.startOffset = offset;
    }
    setEnd(node, offset) {
      this.endContainer = node;
      this.endOffset = offset;
    }
  }

  const context = {
    setTimeout,
    clearTimeout,
    requestAnimationFrame: (fn) => 1,
    cancelAnimationFrame: () => {},
    getComputedStyle: () => ({ display: 'flex', flexDirection: 'row', backgroundColor: 'rgb(0, 0, 0)' }),
    NodeFilter: { SHOW_TEXT: 4 },
    location: {
      origin: 'https://x.com',
      pathname,
      href: `https://x.com${pathname}`,
    },
    document: {
      documentElement: { clientWidth: 1200, clientHeight: 800 },
      createElement: (tag) => new FakeElement(tag),
      createTreeWalker: (root) => createFakeTreeWalker(root),
      createRange: () => new FakeRange(),
      addEventListener() {},
      getElementById: () => null,
      querySelector: () => null,
      querySelectorAll: () => [],
    },
    window: {
      addEventListener(type, fn) {
        if (type === 'message') messageListener = fn;
      },
    },
    IntersectionObserver: FakeIntersectionObserver,
    chrome: {
      runtime: {
        id: 'test',
        sendMessage(msg, respond) {
          bgCalls.push(msg);
          if (sendMessageImpl) sendMessageImpl(msg, respond);
          else respond({ ok: true, results: {} });
        },
      },
      storage: { onChanged: { addListener() {} } },
    },
  };
  context.window.self = context.window;

  const src = readExt('content.js').replace(
    'if (document.body) boot();',
    `globalThis.api = {
      extractTweetFromArticle,
      extractArticleFromDom,
      isInsideQuotedCard,
      findOwnTweetTextEl,
      findTweetHighlightRoots,
      buildDomHighlightRanges,
      ensureTweetPill,
      enqueueTweetForScoring,
      flushScoreQueue,
      recordScoredTweet,
      needsFullRescore,
      spamGramVerdict,
      renderTweetRow,
      richTweetsById,
      scoredById,
      queuedItems,
      pillDescriptor,
    };
    if (document.body) boot();`,
  );
  vm.runInNewContext(src, context);

  return {
    api: context.api,
    context,
    bgCalls,
    observed,
    unobserved,
    triggerVisible: (target) => observerCb?.([{ isIntersecting: true, target }]),
    dispatchHookMessage: (data) => messageListener?.({ source: context.window, data }),
  };
}

function makeHeader(handle, tweetId) {
  return el('div', {}, [
    el('div', { 'data-testid': 'User-Name' }, [
      el('a', { href: `/${handle}` }, [el('span', {}, [handle])]),
      el('span', {}, [`@${handle}`]),
    ]),
    el('a', { href: `/${handle}/status/${tweetId}` }, [el('time', { datetime: '2026-12-11T10:00:00.000Z' }, ['1h'])]),
    el('div', {}, [el('button', { 'data-testid': 'caret' }, ['...'])]),
  ]);
}

test('content.js extracts full X Article DOM, skips embedded tweets/cards, and resolves highlight roots', () => {
  const { api } = loadContent({ pathname: '/gao_wenyao/status/2132020084352663977' });

  const titleEl = el('div', { 'data-testid': 'twitter-article-title' }, ['Deep Dive Into X Articles']);
  const block1 = el('div', { 'data-block': 'true' }, [
    'This is the opening paragraph of our longform article explaining how client extraction works reliably.',
  ]);
  const embeddedTweetBlock = el('div', { 'data-block': 'true' }, [
    el('div', { role: 'link' }, [
      el('div', { 'data-testid': 'User-Name' }, [el('span', {}, ['@otheruser'])]),
      el('a', { href: '/gao_wenyao/status/111111' }, [el('time', { datetime: '2024-01-01T00:00:00.000Z' }, ['old'])]),
      el('div', {}, ['Embedded third party tweet text that must be ignored completely.']),
    ]),
  ]);
  const embeddedCardBlock = el('div', { 'data-block': 'true' }, [
    el('div', { 'data-testid': 'card.wrapper' }, ['Link preview card text to skip.']),
  ]);
  const block2 = el('div', { 'data-block': 'true' }, [
    'And here is the concluding paragraph written by the article author with plenty of tokens to score accurately.',
  ]);

  const richView = el('div', { 'data-testid': 'twitterArticleRichTextView' }, [
    block1,
    embeddedTweetBlock,
    embeddedCardBlock,
    block2,
  ]);
  const readView = el('article', { 'data-testid': 'twitterArticleReadView' }, [titleEl, richView]);
  const article = el('article', { 'data-testid': 'tweet' }, [
    makeHeader('gao_wenyao', '2132020084352663977'),
    readView,
  ]);

  const extracted = api.extractTweetFromArticle(article);
  assert.ok(extracted);
  assert.equal(extracted.id, '2132020084352663977');
  assert.equal(extracted.created_at, '2026-12-11T10:00:00.000Z');
  assert.equal(extracted.is_article, true);
  assert.equal(extracted.is_article_preview, false);
  assert.equal(extracted.article_title, 'Deep Dive Into X Articles');
  assert.match(extracted.text, /^Deep Dive Into X Articles\n\nThis is the opening paragraph/);
  assert.match(extracted.text, /concluding paragraph written by the article author/);
  assert.doesNotMatch(extracted.text, /Embedded third party tweet/);
  assert.doesNotMatch(extracted.text, /Link preview card text/);

  // Highlight roots resolve to title + non-embedded blocks only
  const roots = api.findTweetHighlightRoots(article);
  assert.deepEqual([...roots], [titleEl, block1, block2]);

  // Verify highlight ranges map across title + block1 + block2 cleanly
  const cleaned = extracted.text;
  const p2Idx = cleaned.indexOf('concluding paragraph');
  assert.ok(p2Idx > 0);
  const byTone = { human_strong: [], human_mild: [], ai_mild: [], ai_strong: [] };
  api.buildDomHighlightRanges(
    roots,
    cleaned,
    [
      { start: 0, end: 9, tone: 'human_strong' },
      { start: p2Idx, end: p2Idx + 'concluding paragraph'.length, tone: 'ai_strong' },
    ],
    byTone,
  );
  assert.equal(byTone.human_strong.length, 1);
  assert.equal(byTone.human_strong[0].startContainer.nodeValue.slice(byTone.human_strong[0].startOffset, byTone.human_strong[0].endOffset), 'Deep Dive');
  assert.equal(byTone.ai_strong.length, 1);
  assert.equal(byTone.ai_strong[0].startContainer.nodeValue.slice(byTone.ai_strong[0].startOffset, byTone.ai_strong[0].endOffset), 'concluding paragraph');
});

test('content.js extracts timeline article card DOM and guards against quote-tweet-of-article stealing', () => {
  const { api } = loadContent({ pathname: '/home' });

  // Case A: Author's own timeline article card
  const cover = el('div', { 'data-testid': 'article-cover-image' }, []);
  const cardCopy = el('div', {}, [
    el('div', {}, ['The Future of Local AI Detection']),
    el('div', {}, [
      'A concise timeline preview describing how we score longform posts without sending extra requests to X.',
    ]),
  ]);
  const cardArticle = el('article', { 'data-testid': 'tweet' }, [
    makeHeader('alice', '888'),
    el('div', { role: 'link' }, [cover, cardCopy]),
  ]);

  const cardExtracted = api.extractTweetFromArticle(cardArticle);
  assert.ok(cardExtracted);
  assert.equal(cardExtracted.is_article, true);
  assert.equal(cardExtracted.is_article_preview, true);
  assert.equal(cardExtracted.article_title, 'The Future of Local AI Detection');
  assert.match(cardExtracted.text, /The Future of Local AI Detection/);
  assert.match(cardExtracted.text, /concise timeline preview/);
  assert.deepEqual([...api.findTweetHighlightRoots(cardArticle)], [cardCopy]);

  // Verify highlight ranges map cleanly across separate title & preview child divs on timeline card
  const cardByTone = { human_strong: [], human_mild: [], ai_mild: [], ai_strong: [] };
  const previewNeedle = 'concise timeline preview';
  const prevPos = cardExtracted.text.indexOf(previewNeedle);
  assert.ok(prevPos > 0);
  api.buildDomHighlightRanges(
    api.findTweetHighlightRoots(cardArticle),
    cardExtracted.text,
    [
      { start: 0, end: 10, tone: 'human_mild' },
      { start: prevPos, end: prevPos + previewNeedle.length, tone: 'ai_mild' },
    ],
    cardByTone,
  );
  assert.equal(cardByTone.human_mild.length, 1);
  assert.equal(cardByTone.ai_mild.length, 1);
  assert.equal(
    cardByTone.ai_mild[0].startContainer.nodeValue.slice(
      cardByTone.ai_mild[0].startOffset,
      cardByTone.ai_mild[0].endOffset,
    ),
    previewNeedle,
  );

  // Case B: Bare quote-tweet of someone else's X Article — MUST NOT steal quoted article card or quoted tweetText!
  const quotedCover = el('div', { 'data-testid': 'article-cover-image' }, []);
  const quotedCopy = el('div', {}, [
    el('div', {}, ['Someone Elses Long Article Title That Should Not Be Stolen']),
    el('div', {}, [
      'This quoted article preview belongs to @otherauthor and must never be scored as @quoter prose.',
    ]),
  ]);
  const quotedTweetText = el('div', { 'data-testid': 'tweetText' }, [
    'Quoted tweet text from another author that must never be stolen either.',
  ]);
  const quoteWrapper = el('div', { role: 'link' }, [
    el('div', { 'data-testid': 'User-Name' }, [el('span', {}, ['@otherauthor'])]),
    quotedTweetText,
    el('div', {}, [quotedCover, quotedCopy]),
  ]);
  const bareQuoteArticle = el('article', { 'data-testid': 'tweet' }, [
    makeHeader('quoter', '999'),
    quoteWrapper,
  ]);

  const bareQuoteExtracted = api.extractTweetFromArticle(bareQuoteArticle);
  assert.ok(bareQuoteExtracted);
  assert.equal(bareQuoteExtracted.id, '999');
  assert.equal(bareQuoteExtracted.text, '');
  assert.equal(bareQuoteExtracted.is_article, false);
  assert.equal(api.findOwnTweetTextEl(bareQuoteArticle), null);
  assert.equal(api.findTweetHighlightRoots(bareQuoteArticle).length, 0);

  // Case C: Quote-tweet WITH commentary scores only the quoter's own commentary
  const ownComment = el('div', { 'data-testid': 'tweetText' }, [
    'Great analysis here, I completely agree with the point about structured content blocks.',
  ]);
  const commentQuoteArticle = el('article', { 'data-testid': 'tweet' }, [
    makeHeader('quoter', '1000'),
    ownComment,
    quoteWrapper,
  ]);
  const commentQuoteExtracted = api.extractTweetFromArticle(commentQuoteArticle);
  assert.equal(commentQuoteExtracted.is_article, false);
  assert.match(commentQuoteExtracted.text, /^Great analysis here/);
  assert.doesNotMatch(commentQuoteExtracted.text, /Someone Elses Long Article/);
});

test('content.js upgrades cached article preview to full article and never downgrades back', async () => {
  const { api, observed, unobserved, bgCalls, dispatchHookMessage } = loadContent({
    pathname: '/gao_wenyao/status/2132020084352663977',
    sendMessageImpl: (msg, respond) => {
      if (msg.type === 'spamgram-score-tweets') {
        const results = {};
        for (const it of msg.items) {
          results[it.id] = {
            id: it.id,
            handle: it.handle,
            scorable: true,
            is_article: !!it.is_article,
            is_article_preview: !!it.is_article_preview,
            article_title: it.article_title ?? null,
            raw_text: it.text,
            raw_text_len: it.text.length,
            cleaned_text: it.text,
            aligned_score: it.is_article_preview ? 0.2 : -0.8,
            pred_default: it.is_article_preview ? 1 : 0,
            pred_strict: it.is_article_preview ? 1 : 0,
            pred_alt: 0,
            pred_caution: 0,
            word_count: it.text.split(/\s+/).length,
            token_count: it.text.split(/\s+/).length,
          };
        }
        respond({ ok: true, results });
      }
    },
  });

  const previewText =
    'Preview Title\n\nThis is a forty word preview of an X Article captured from the user timeline before opening the full document on the detail page.';
  const fullText =
    'Preview Title\n\n' +
    'This is the complete ten-thousand-character article body with detailed technical prose across many paragraphs. '.repeat(90);

  // 1. Seed preview cache entry (as if scored on timeline)
  api.recordScoredTweet({
    id: '2132020084352663977',
    handle: 'gao_wenyao',
    scorable: true,
    is_article: true,
    is_article_preview: true,
    raw_text: previewText,
    cleaned_text: previewText,
    aligned_score: 0.2,
    pred_default: 1,
    pred_strict: 1,
    pred_alt: 0,
    pred_caution: 0,
    token_count: 35,
  });

  // Check UI labels for preview
  const previewVerdict = api.spamGramVerdict(api.scoredById.get('2132020084352663977'), {
    tid: '2132020084352663977',
    handle: 'gao_wenyao',
    snapshot: { is_article: true, is_article_preview: true, text: previewText },
  });
  assert.match(previewVerdict.html, /Article preview · open article for full score/);
  assert.match(api.renderTweetRow(api.scoredById.get('2132020084352663977')), /Article preview/);

  // 2. Open full article detail DOM -> ensureTweetPill detects stalePreview and re-observes!
  const fullArticleDom = el('article', { 'data-testid': 'tweet' }, [
    makeHeader('gao_wenyao', '2132020084352663977'),
    el('article', { 'data-testid': 'twitterArticleReadView' }, [
      el('div', { 'data-testid': 'twitter-article-title' }, ['Preview Title']),
      el('div', { 'data-testid': 'twitterArticleRichTextView' }, [
        el('div', { 'data-block': 'true' }, [fullText]),
      ]),
    ]),
  ]);

  api.ensureTweetPill(fullArticleDom);
  assert.equal(unobserved.includes(fullArticleDom), true, 'must unobserve before re-observing stale preview');
  assert.equal(observed.includes(fullArticleDom), true, 'must observe article for full re-score');

  // 3. Full article arrives via hook.js message -> automatically enqueues upgrade and scores!
  dispatchHookMessage({
    spamgramTweets: [
      {
        id: '2132020084352663977',
        handle: 'gao_wenyao',
        text: fullText,
        is_article: true,
        is_article_preview: false,
        article_id: '9001',
        article_title: 'Preview Title',
      },
    ],
  });
  assert.equal(api.queuedItems.has('2132020084352663977'), true);
  await api.flushScoreQueue();
  assert.equal(bgCalls.length, 1);

  const upgraded = api.scoredById.get('2132020084352663977');
  assert.equal(upgraded.is_article, true);
  assert.equal(upgraded.is_article_preview, false);
  assert.equal(upgraded.aligned_score, -0.8);
  assert.ok(upgraded.raw_text_len > 5000);

  // Check UI labels for full article
  const fullVerdict = api.spamGramVerdict(upgraded, {
    tid: '2132020084352663977',
    handle: 'gao_wenyao',
    snapshot: { is_article: true, is_article_preview: false, text: fullText },
  });
  assert.match(fullVerdict.html, /Article/);
  assert.doesNotMatch(fullVerdict.html, /Article preview/);
  assert.match(api.renderTweetRow(upgraded), /<span>Article<\/span>/);

  // 4. Subsequent preview arrival MUST NOT downgrade richTweetsById or scoredById!
  dispatchHookMessage({
    spamgramTweets: [
      {
        id: '2132020084352663977',
        handle: 'gao_wenyao',
        text: previewText,
        is_article: true,
        is_article_preview: true,
        article_id: '9001',
        article_title: 'Preview Title',
      },
    ],
  });
  assert.equal(api.richTweetsById.get('2132020084352663977').is_article_preview, false);
  assert.ok(api.richTweetsById.get('2132020084352663977').text.length > 5000);

  api.recordScoredTweet({
    id: '2132020084352663977',
    handle: 'gao_wenyao',
    scorable: true,
    is_article: true,
    is_article_preview: true,
    raw_text: previewText,
    cleaned_text: previewText,
    aligned_score: 0.99,
  });
  assert.equal(api.scoredById.get('2132020084352663977').is_article_preview, false);
  assert.equal(api.scoredById.get('2132020084352663977').aligned_score, -0.8);
});

// ---- 3. background.js tests ----

function loadBackground(fetchImpl, initialSession = { sgCacheVersion: 4, sgTweets: {} }) {
  let handler;
  const sessionData = { ...initialSession };
  const chrome = {
    runtime: {
      onMessage: {
        addListener: (fn) => {
          handler = fn;
        },
      },
    },
    storage: {
      local: { get: async () => ({}) },
      session: {
        setAccessLevel: async () => {},
        get: async (keys) => {
          const out = {};
          for (const k of Array.isArray(keys) ? keys : [keys]) out[k] = sessionData[k];
          return out;
        },
        set: async (obj) => Object.assign(sessionData, obj),
        remove: async (keys) => {
          for (const k of Array.isArray(keys) ? keys : [keys]) delete sessionData[k];
        },
      },
    },
  };
  vm.runInNewContext(readExt('background.js'), { chrome, fetch: fetchImpl, setTimeout, clearTimeout });
  const send = (msg) => new Promise((resolve) => handler(msg, {}, resolve));
  return { send, sessionData };
}

test('background.js upgrades preview -> full, refuses downgrade, and separates inflight keys for preview vs full', async () => {
  const scoreRequests = [];
  const pendingFetches = [];

  const fetchImpl = async (url, opts) => {
    if (url.endsWith('/v1/score')) {
      const body = JSON.parse(opts.body);
      scoreRequests.push(body.items);
      return new Promise((resolve) => {
        pendingFetches.push({
          items: body.items,
          finish: () => {
            const results = body.items.map((it) => ({
              id: it.id,
              handle: it.handle,
              raw_text: it.text,
              cleaned_text: it.text,
              word_count: it.text.split(/\s+/).length,
              token_count: it.text.split(/\s+/).length,
              scorable: true,
              tweet_label: it.is_article_preview ? 'ai' : 'human',
              tweet_ai_pct: it.is_article_preview ? 95 : 2,
              aligned_score: it.is_article_preview ? 0.3 : -0.85,
              pred_default: it.is_article_preview ? 1 : 0,
              pred_strict: it.is_article_preview ? 1 : 0,
              pred_alt: 0,
              pred_caution: 0,
              highlights: [],
            }));
            resolve({
              ok: true,
              text: async () => JSON.stringify({ results, latency_ms: 10, cache_hits: 0, cache_misses: results.length }),
            });
          },
        });
      });
    }
    if (url.includes('/v1/author')) {
      return {
        ok: true,
        text: async () =>
          JSON.stringify({
            tweets: [
              {
                id: '777',
                handle: 'gao_wenyao',
                raw_text: 'Short preview returned from server author cache with only two hundred characters.',
                cleaned_text: 'Short preview returned from server author cache with only two hundred characters.',
                scorable: true,
                aligned_score: 0.4,
                word_count: 14,
                token_count: 18,
              },
            ],
          }),
      };
    }
    throw new Error(`Unexpected URL ${url}`);
  };

  const { send, sessionData } = loadBackground(fetchImpl, {
    sgCacheVersion: 3, // Old version should auto-clear on hydrate
    sgTweets: { stale: { id: 'stale' } },
  });

  const previewText = 'Title\n\nShort timeline preview text with enough words to score as a preview card.';
  const fullText = 'Title\n\n' + 'Full article body sentence with plenty of genuine human writing. '.repeat(40);

  // Fire preview score (stays in-flight)
  const pPreview = send({
    type: 'spamgram-score-tweets',
    items: [{ id: '777', handle: 'gao_wenyao', text: previewText, is_article: true, is_article_preview: true, article_id: 'a1', article_title: 'Title' }],
  });
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(pendingFetches.length, 1);
  // Old v3 cache was wiped and bumped to v4
  assert.equal(sessionData.sgCacheVersion, 4);
  assert.equal(Object.keys(sessionData.sgTweets).length, 0);

  // While preview ('777:p') is STILL in-flight, fire full article ('777:f') -> MUST NOT coalesce onto preview!
  const pFull = send({
    type: 'spamgram-score-tweets',
    items: [{ id: '777', handle: 'gao_wenyao', text: fullText, is_article: true, is_article_preview: false, article_id: 'a1', article_title: 'Title' }],
  });
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(pendingFetches.length, 2, 'full article must start its own request even while preview is inflight');

  // Resolve FULL FIRST, then resolve PREVIEW SECOND (worst-case race!)
  pendingFetches[1].finish();
  const fullResp = await pFull;
  assert.equal(fullResp.results['777'].is_article_preview, false);
  assert.equal(fullResp.results['777'].aligned_score, -0.85);
  assert.equal(fullResp.results['777'].raw_text_len, fullText.length);

  pendingFetches[0].finish();
  const latePreviewResp = await pPreview;
  // Late preview MUST NOT overwrite full article in cache or returned result!
  assert.equal(latePreviewResp.results['777'].is_article_preview, false);
  assert.equal(latePreviewResp.results['777'].aligned_score, -0.85);

  // Subsequent preview request hits cache and returns the full article without hitting /v1/score
  const cachedResp = await send({
    type: 'spamgram-score-tweets',
    items: [{ id: '777', handle: 'gao_wenyao', text: previewText, is_article: true, is_article_preview: true }],
  });
  assert.equal(scoreRequests.length, 2);
  assert.equal(cachedResp.results['777'].is_article_preview, false);
  assert.equal(cachedResp.results['777'].aligned_score, -0.85);

  // /v1/author hydration returning a shorter preview MUST NOT downgrade tweetCache!
  const authorResp = await send({ type: 'spamgram-get-author-tweets', handle: 'gao_wenyao' });
  const rec = authorResp.tweets.find((t) => t.id === '777');
  assert.ok(rec);
  assert.equal(rec.is_article_preview, false);
  assert.equal(rec.aligned_score, -0.85);
  assert.equal(rec.raw_text_len, fullText.length);
});

test('background.js upgrades cached preview when full article arrives sequentially', async () => {
  let calls = 0;
  const fetchImpl = async (url, opts) => {
    calls++;
    const body = JSON.parse(opts.body);
    const results = body.items.map((it) => ({
      id: it.id,
      handle: it.handle,
      raw_text: it.text,
      cleaned_text: it.text,
      word_count: it.text.split(/\s+/).length,
      token_count: it.text.split(/\s+/).length,
      scorable: true,
      tweet_label: it.is_article_preview ? 'uncertain' : 'human',
      tweet_ai_pct: it.is_article_preview ? 50 : 1,
      aligned_score: it.is_article_preview ? -0.1 : -0.9,
      pred_default: 0,
      pred_strict: 0,
      pred_alt: 0,
      pred_caution: 0,
      highlights: [],
    }));
    return {
      ok: true,
      text: async () => JSON.stringify({ results, latency_ms: 5, cache_hits: 0, cache_misses: 1 }),
    };
  };

  const { send } = loadBackground(fetchImpl);
  const previewText = 'Title\n\nShort timeline preview snippet with more than ten words to score.';
  const fullText = 'Title\n\n' + 'Full detailed article body text with hundreds of words. '.repeat(30);

  const r1 = await send({
    type: 'spamgram-score-tweets',
    items: [{ id: '321', handle: 'bob', text: previewText, is_article: true, is_article_preview: true }],
  });
  assert.equal(calls, 1);
  assert.equal(r1.results['321'].is_article_preview, true);
  assert.equal(r1.results['321'].aligned_score, -0.1);

  const r2 = await send({
    type: 'spamgram-score-tweets',
    items: [{ id: '321', handle: 'bob', text: fullText, is_article: true, is_article_preview: false }],
  });
  assert.equal(calls, 2, 'full article must bypass preview cache entry and re-score');
  assert.equal(r2.results['321'].is_article_preview, false);
  assert.equal(r2.results['321'].aligned_score, -0.9);
  assert.equal(r2.results['321'].raw_text_len, fullText.length);
});

test('content.js falls back to longformRichTextComponent innerText when no data-block nodes exist', () => {
  const { api } = loadContent({ pathname: '/writer/status/4242' });
  const richFallback = el('div', { 'data-testid': 'longformRichTextComponent' }, [
    el('p', {}, ['First fallback paragraph with enough words to exceed the ten word minimum threshold.']),
    el('p', {}, ['Second fallback paragraph confirming innerText fallback works cleanly.']),
  ]);
  const article = el('article', { 'data-testid': 'tweet' }, [
    makeHeader('writer', '4242'),
    el('article', { 'data-testid': 'twitterArticleReadView' }, [
      el('div', { 'data-testid': 'twitter-article-title' }, ['Fallback Heading']),
      richFallback,
    ]),
  ]);

  const extracted = api.extractTweetFromArticle(article);
  assert.equal(extracted.is_article, true);
  assert.equal(extracted.is_article_preview, false);
  assert.match(extracted.text, /^Fallback Heading\n\nFirst fallback paragraph/);
  assert.match(extracted.text, /Second fallback paragraph/);
});

test('background.js /v1/author hydration upgrades a cached preview when server holds full article', async () => {
  const fullText = 'Title\n\n' + 'Complete longform article stored in Molino SQLite cache. '.repeat(25);
  const fetchImpl = async (url, opts) => {
    if (url.endsWith('/v1/score')) {
      const body = JSON.parse(opts.body);
      const it = body.items[0];
      return {
        ok: true,
        text: async () =>
          JSON.stringify({
            results: [
              {
                id: it.id,
                handle: it.handle,
                raw_text: it.text,
                cleaned_text: it.text,
                scorable: true,
                aligned_score: 0.15,
                word_count: 15,
                token_count: 20,
              },
            ],
          }),
      };
    }
    if (url.includes('/v1/author')) {
      return {
        ok: true,
        text: async () =>
          JSON.stringify({
            tweets: [
              {
                id: '555',
                handle: 'carol',
                raw_text: fullText,
                cleaned_text: fullText,
                scorable: true,
                aligned_score: -0.75,
                word_count: 200,
                token_count: 250,
              },
            ],
          }),
      };
    }
    throw new Error(`Unexpected URL ${url}`);
  };

  const { send } = loadBackground(fetchImpl);
  await send({
    type: 'spamgram-score-tweets',
    items: [
      {
        id: '555',
        handle: 'carol',
        text: 'Title\n\nShort timeline preview snippet with more than ten words to score.',
        is_article: true,
        is_article_preview: true,
        article_id: 'art555',
        article_title: 'Title',
      },
    ],
  });

  const authorResp = await send({ type: 'spamgram-get-author-tweets', handle: 'carol' });
  const rec = authorResp.tweets.find((t) => t.id === '555');
  assert.ok(rec);
  assert.equal(rec.is_article, true);
  assert.equal(rec.is_article_preview, false);
  assert.equal(rec.article_id, 'art555');
  assert.equal(rec.aligned_score, -0.75);
  assert.equal(rec.raw_text_len, fullText.length);
});
