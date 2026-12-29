# Chrome Web Store Submission Package — SpamGram

Ready-to-paste metadata, disclosures, permission justifications, and verification steps for submitting `dist/spamgram-extension-v1.0.0.zip` on the [Chrome Web Store Developer Dashboard](https://chrome.google.com/webstore/devconsole/).

---

## 1. Store Listing

- **Chrome Web Store Item ID:** `iljhjbgfchjjaojkkfkadjkedkjheaif`
- **Public Store URL (once approved):** `https://chromewebstore.google.com/detail/iljhjbgfchjjaojkkfkadjkedkjheaif`
- **Developer Console URL:** `https://chrome.google.com/webstore/devconsole/464c3ceb-833b-42bc-98e7-8d0e0dae07cc/iljhjbgfchjjaojkkfkadjkedkjheaif/edit/status`
- **Package file:** `dist/spamgram-extension-v1.0.0.zip` (built via `./store/build_zip.sh`)
- **Name:** `SpamGram — AI Detector for X`
- **Short Summary (max 132 chars):**
  `Detects AI-generated posts on X, highlights likely AI-written spans on click, and shows account-level summaries on profiles.`
- **Category:** `Productivity` (or `Social & Communication`)
- **Language:** `English (United States)`
- **Homepage URL:** `https://github.com/corbt/spamgram`
- **Support URL:** `https://github.com/corbt/spamgram/issues`
- **Privacy Policy URL:** `https://spamgram-production.up.railway.app/privacy`

### Detailed Description

```
SpamGram helps you spot AI-generated posts while browsing X (x.com).

WHAT IT DOES
• Inline post indicators: Displays a subtle status icon on public posts long enough to score reliably (green for likely human, orange for likely AI, neutral gray for uncertain or short posts).
• Click-to-inspect token highlights: Click any post's icon to open a popover showing the calibrated AI likelihood score and highlight likely AI-written vs. human-written spans directly on the post.
• Profile summaries: Visit any public X profile to see an inline summary card aggregating scored posts and replies from that account, with filters and an optional shareable PNG card.
• Optional Pangram second opinion (BYOK): Add your own Pangram API key in the extension popup if you want to compare any post against Pangram on demand.

PRIVACY & TRANSPARENCY
• Open source: Both this Chrome extension and the inference API server are open source at https://github.com/corbt/spamgram.
• Minimal public data only: Only visible public post text, post ID, author handle, timestamp, and reply/article flags are sent over HTTPS to compute AI scores.
• Protected accounts skipped: Posts from locked/protected X accounts are skipped client-side and are never transmitted.
• No training-data retention or tracking: The public server never logs your browsing history, never sells data, and never stores user-submitted posts for model training.
• Full user control: Toggle automatic scoring off at any time in the popup to use click-to-score mode, clear the local session cache, or remove your optional Pangram API key.
```

---

## 2. Privacy Practices Tab (Developer Dashboard)

### Single Purpose Description
```
Estimates whether public posts on X (x.com) are likely human-written or AI-generated, highlights likely AI/human text spans on click, and summarizes scored posts on public X profile pages.
```

### Permission Justifications

- **`storage`:**
  `Stores user preferences (auto-score toggle), an ephemeral browser session cache of recently scored public posts (cleared on browser close), and an optional user-provided Pangram API key locally on the user's device.`

- **Host permission (`https://spamgram-production.up.railway.app/*`):**
  `Required so the extension's background service worker can send public X post text over HTTPS to the SpamGram inference API to compute AI-detection scores and token-level highlights, and optionally proxy user-initiated Pangram checks when the user configures their own Pangram API key.`

- **Content scripts on `https://x.com/*` (including `hook.js` in `"world": "MAIN"`):**
  `content.js injects lightweight score indicators, click-to-view span highlights, and profile summary cards on x.com. hook.js runs passively in the MAIN world strictly as a read-only observer of X's already-fetched public GraphQL timeline/profile responses so long posts (Note Tweets) and X Articles can be read cleanly without DOM truncation. hook.js never reads cookies or authentication headers, never makes network requests, and skips protected/locked accounts.`

- **Are you using remote code?**
  `No — all executable JavaScript and CSS are bundled directly inside the extension package.`

### Data Usage Disclosures (Checkboxes)

Check **ONLY**:
- [x] **Website content** — *Text of visible public posts on `x.com` (only when auto-scoring is enabled or the user clicks a post to score it), transmitted over HTTPS solely to compute AI-detection verdicts and highlights.*

Leave **UNCHECKED**:
- [ ] Personally identifiable information
- [ ] Health information
- [ ] Financial and payment information
- [ ] Authentication information
- [ ] Personal communications
- [ ] Location
- [ ] Web history
- [ ] User activity

### Limited Use Certifications (Check all 3)
- [x] I do not sell or transfer user data to third parties, outside of the approved use cases
- [x] I do not use or transfer user data for purposes that are unrelated to my item's single purpose
- [x] I do not use or transfer user data to determine creditworthiness or for lending purposes

---

## 3. Reviewer Test Instructions (Paste in "Instructions for testing" if shown)

```
1. Install the extension and click the SpamGram toolbar icon to verify the server status shows "Connected".
2. Visit any public profile or post on https://x.com (note: X may require signing into an X account to browse timelines).
3. Public posts with at least ~10 words display a small indicator icon in the post header/action area.
4. Click any scored post's icon to view the SpamGram verdict popover and live token-level highlights directly on the post text.
5. Visit any public profile page (e.g. https://x.com/OpenAI or https://x.com/karpathy) to view the inline account summary card above the Posts/Replies tabs.
6. Optional BYOK Pangram check: Switching to "Pangram" inside a post report without a key configured prompts the user to optionally add their own Pangram API key in the popup (no server-side key is used).
```

---

## 4. Promotional Graphics (`store/assets/`)

- `store-icon-128.png` — 128×128 store icon (copied from `extension/icons/128.png`)
- `screenshot-1-feed.png` — 1280×800 feed + click-to-highlight report showcase
- `screenshot-2-profile.png` — 1280×800 public profile summary card showcase
- `screenshot-3-popup.png` — 1280×800 popup controls & privacy transparency showcase
- `promo-small-440x280.png` — 440×280 small promotional tile
