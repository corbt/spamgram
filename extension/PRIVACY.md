# SpamGram — Privacy Policy

Effective date: December 29, 2026

## 1. What SpamGram Does

SpamGram is a Chrome extension that estimates whether public posts on X (`x.com`) are likely human-written or AI-generated, highlights token-level AI/human spans when you click a post's badge, and summarizes scored posts on public profile pages.

## 2. Data Processed

- **Public X post content:** When automatic scoring is enabled (or when you click a post's icon to score it manually), the extension sends only the minimum public post data required for scoring over HTTPS: post text, post ID, author handle, timestamp, and whether the post is a reply or article.
- **Protected accounts are skipped:** Posts from protected/locked X accounts are skipped client-side and are never transmitted to the server.
- **No authentication or personal profile data:** SpamGram never reads or transmits your X cookies, login credentials, direct messages, bookmarks, or browsing activity outside `x.com`.
- **Optional Pangram API key (BYOK):** If you optionally enter your own Pangram API key in the extension popup, it is stored solely on your device in `chrome.storage.local`. When you click **Pangram** on a scored post, your API key and that post's cleaned text are sent over HTTPS to the SpamGram proxy, which forwards the request to Pangram (`text.external-api.pangram.com`) and returns the verdict. The server does not log, store, or cache your API key.

## 3. How Data Is Used & Retained

- **Single purpose only:** Post text is processed exclusively to compute AI-detection verdicts and token-level highlights for display inside the extension.
- **No training-data collection or user tracking:** The public SpamGram server does **not** retain user-submitted posts for model training, does **not** log browsing history, and does **not** sell or share data for advertising or analytics.
- **Ephemeral score caching:** To reduce latency and duplicate inference on widely viewed public posts, computed scores for public posts may be cached temporarily in server memory (up to 24 hours, cleared automatically on restart) and in your browser's session storage (`chrome.storage.session`, cleared when you close your browser or click *Clear session cache*).
- **Upstream inference providers:** Tokenized post text is sent server-side to the configured AI inference backend (CoreWeave Forge or Thinking Machines) to compute detection scores. Optional BYOK Pangram checks forward cleaned text to Pangram using your key.

## 4. Chrome Web Store Limited Use Compliance

SpamGram complies with the Chrome Web Store User Data Policy, including the Limited Use requirements.

## 5. User Controls & Contact

You can disable automatic scoring at any time in the extension popup to use click-to-score mode, clear the browser session cache, or delete your optional Pangram API key. For privacy questions, open an issue at https://github.com/corbt/spamgram/issues or email `kyle+spamgram@corbt.com`.
