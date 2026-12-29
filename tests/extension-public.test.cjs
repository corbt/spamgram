const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const readExt = (name) => readFileSync(join(__dirname, '../extension', name), 'utf8');

test('public extension has zero personal Molino/Tailscale references or training-data copy', () => {
  for (const file of ['manifest.json', 'background.js', 'content.js', 'hook.js', 'popup.html', 'popup.js', 'PRIVACY.md']) {
    const src = readExt(file);
    assert.ok(!/molino/i.test(src), `${file} must not reference molino`);
    assert.ok(!src.includes('tail613e8a'), `${file} must not reference personal tailnet`);
    assert.ok(!src.includes('8445'), `${file} must not reference personal port 8445`);
  }
  const manifest = JSON.parse(readExt('manifest.json'));
  assert.equal(manifest.manifest_version, 3);
  assert.ok(manifest.description.length <= 132, 'CWS manifest description must be <= 132 chars');
  assert.deepEqual(manifest.permissions, ['storage']);
  assert.equal(manifest.host_permissions.length, 1);
  assert.ok(manifest.host_permissions[0].startsWith('https://'));
});

test('hook.js skips protected accounts and emits minimal public fields only', async () => {
  const posted = [];
  const sampleBody = {
    data: {
      home: {
        home_timeline_urt: {
          instructions: [
            {
              entries: [
                {
                  content: {
                    itemContent: {
                      tweet_results: {
                        result: {
                          rest_id: '1001',
                          core: {
                            user_results: {
                              result: {
                                rest_id: 'u1',
                                legacy: {
                                  screen_name: 'lockeduser',
                                  name: 'Locked',
                                  protected: true,
                                  followers_count: 500,
                                  description: 'private bio',
                                },
                              },
                            },
                          },
                          legacy: {
                            full_text: 'Private locked tweet that must never leave the browser at all.',
                            favorite_count: 10,
                          },
                        },
                      },
                    },
                  },
                },
                {
                  content: {
                    itemContent: {
                      tweet_results: {
                        result: {
                          rest_id: '1002',
                          core: {
                            user_results: {
                              result: {
                                rest_id: 'u2',
                                legacy: {
                                  screen_name: 'publicuser',
                                  name: 'Public User',
                                  protected: false,
                                  followers_count: 9999,
                                  description: 'should not be collected',
                                },
                              },
                            },
                          },
                          legacy: {
                            full_text: 'This is a normal public post with enough words to be scored safely.',
                            favorite_count: 42,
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
  };

  let capturedFetch;
  const ctx = {
    URL,
    BigInt,
    Date,
    Map,
    Set,
    location: { origin: 'https://x.com', pathname: '/home', href: 'https://x.com/home' },
    XMLHttpRequest: { prototype: { open() {} } },
    window: {
      postMessage(msg) {
        posted.push(msg);
      },
      fetch: async () => ({
        clone: () => ({ json: async () => sampleBody }),
      }),
    },
  };
  ctx.window.window = ctx.window;
  vm.runInNewContext(readExt('hook.js'), ctx);
  capturedFetch = ctx.window.fetch;
  await capturedFetch('https://x.com/i/api/graphql/abc123/HomeTimeline');
  await new Promise((r) => setImmediate(r));

  assert.equal(posted.length, 1);
  assert.equal(posted[0].spamgramTweets.length, 1);
  const t = posted[0].spamgramTweets[0];
  assert.equal(t.id, '1002');
  assert.equal(t.handle, 'publicuser');
  assert.equal(t.metrics, undefined);
  assert.equal(t.entities, undefined);
  assert.equal(t.media, undefined);
  assert.equal(t.author.followers, undefined);
  assert.equal(t.author.bio, undefined);
});

test('background.js sends minimal /v1/score payload and forwards BYOK Pangram key header only on /v1/pangram', async () => {
  const localData = {};
  const sessionData = {};
  const fetchCalls = [];
  let listener;

  const ctx = {
    URL,
    BigInt,
    Date,
    Map,
    Set,
    setTimeout,
    clearTimeout,
    fetch: async (url, opts) => {
      fetchCalls.push({ url, opts });
      if (url.endsWith('/v1/score')) {
        return {
          ok: true,
          status: 200,
          text: async () => JSON.stringify({
            ok: true,
            results: [{ id: '555', handle: 'alice', scorable: true, tweet_label: 'human', cleaned_text: 'clean text' }],
          }),
        };
      }
      if (url.endsWith('/v1/pangram')) {
        return {
          ok: true,
          status: 200,
          text: async () => JSON.stringify({
            cached: false,
            prediction_short: 'Human',
            fraction_ai: 0.0,
            fraction_ai_assisted: 0.0,
            cleaned_text: 'clean text',
            highlights: [],
          }),
        };
      }
      return { ok: true, status: 200, text: async () => JSON.stringify({ ok: true }) };
    },
    chrome: {
      storage: {
        local: {
          get: async (keys) => {
            if (typeof keys === 'string') return { [keys]: localData[keys] };
            const out = {};
            for (const k of keys) out[k] = localData[k];
            return out;
          },
          set: async (obj) => Object.assign(localData, obj),
          remove: async (keys) => {
            for (const k of [].concat(keys)) delete localData[k];
          },
        },
        session: {
          setAccessLevel: async () => {},
          get: async (keys) => {
            const out = {};
            for (const k of [].concat(keys)) out[k] = sessionData[k];
            return out;
          },
          set: async (obj) => Object.assign(sessionData, obj),
          remove: async (keys) => {
            for (const k of [].concat(keys)) delete sessionData[k];
          },
        },
      },
      runtime: {
        onMessage: {
          addListener(fn) {
            listener = fn;
          },
        },
      },
    },
  };

  vm.runInNewContext(readExt('background.js'), ctx);

  const send = (msg) => new Promise((resolve) => listener(msg, {}, resolve));

  // 1. Score request strips extraneous fields and never sends X-Pangram-Api-Key
  const scoreRes = await send({
    type: 'spamgram-score-tweets',
    items: [
      {
        id: '555',
        handle: 'alice',
        text: 'A public post with plenty of words so we can verify minimal payload transmission.',
        metrics: { likes: 123 },
        page_url: 'https://x.com/home',
      },
    ],
  });
  assert.equal(scoreRes.ok, true);
  assert.equal(fetchCalls.length, 1);
  const sentBody = JSON.parse(fetchCalls[0].opts.body);
  assert.equal(sentBody.context, undefined);
  assert.equal(sentBody.items[0].metrics, undefined);
  assert.equal(sentBody.items[0].page_url, undefined);
  assert.equal(fetchCalls[0].opts.headers['X-Pangram-Api-Key'], undefined);

  // 2. Pangram without saved key fails locally without network call
  const noKeyRes = await send({ type: 'spamgram-pangram', id: '555', cleaned_text: 'clean text' });
  assert.equal(noKeyRes.ok, false);
  assert.equal(noKeyRes.missingKey, true);
  assert.equal(fetchCalls.length, 1);

  // 3. Pangram with user's local key forwards header to /v1/pangram
  localData.sgPangramApiKey = 'pg_test_user_key_9999';
  const withKeyRes = await send({ type: 'spamgram-pangram', id: '555', cleaned_text: 'clean text' });
  assert.equal(withKeyRes.ok, true);
  assert.equal(fetchCalls.length, 2);
  assert.equal(fetchCalls[1].opts.headers['X-Pangram-Api-Key'], 'pg_test_user_key_9999');
});
