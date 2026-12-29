"""Static HTML pages served by the SpamGram public API (`/` and `/privacy`)."""

from __future__ import annotations

LANDING_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>SpamGram — AI Detector for X</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; max-width: 680px; margin: 48px auto; padding: 0 20px; color: #0f1419; line-height: 1.6; }
    h1 { font-size: 28px; margin-bottom: 8px; }
    p { color: #3c4852; }
    a { color: #1d9bf0; text-decoration: none; }
    a:hover { text-decoration: underline; }
    .box { background: #f7f9f9; border: 1px solid #e1e8ed; border-radius: 12px; padding: 16px 20px; margin-top: 24px; }
    code { background: #eef3f4; padding: 2px 6px; border-radius: 4px; font-size: 13px; }
  </style>
</head>
<body>
  <h1>SpamGram</h1>
  <p>Open-source Chrome extension and inference API for detecting AI-generated posts and highlighting likely AI-written spans on X.</p>
  <div class="box">
    <p><strong>Links</strong></p>
    <ul>
      <li><a href="https://github.com/corbt/spamgram">Source code on GitHub</a></li>
      <li><a href="/privacy">Privacy Policy</a></li>
      <li><a href="/health">Service Health (JSON)</a></li>
    </ul>
  </div>
</body>
</html>
"""

PRIVACY_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>SpamGram Privacy Policy</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; max-width: 720px; margin: 48px auto; padding: 0 20px 64px; color: #0f1419; line-height: 1.65; }
    h1 { font-size: 28px; margin-bottom: 4px; }
    h2 { font-size: 18px; margin-top: 28px; }
    p, li { color: #2f3b44; }
    .meta { color: #536471; font-size: 14px; margin-bottom: 24px; }
    a { color: #1d9bf0; }
  </style>
</head>
<body>
  <h1>SpamGram — Privacy Policy</h1>
  <p class="meta">Effective date: December 29, 2026 &middot; <a href="https://github.com/corbt/spamgram">github.com/corbt/spamgram</a></p>

  <h2>1. What SpamGram Does</h2>
  <p>SpamGram is a Chrome extension that estimates whether public posts on X (<code>x.com</code>) are likely human-written or AI-generated, displays token-level highlights when you click a post's badge, and summarizes scored posts on public profile pages.</p>

  <h2>2. Data Processed</h2>
  <ul>
    <li><strong>Public X post content:</strong> When automatic scoring is enabled (or when you click a post's icon to score it manually), the extension sends only the minimum data needed to score visible public posts to the SpamGram inference server over HTTPS: the post text, post ID, author handle, timestamp, and whether the post is a reply or article.</li>
    <li><strong>Protected accounts are skipped:</strong> Posts from protected/locked X accounts are skipped client-side and are not sent to the server.</li>
    <li><strong>No authentication or personal profile data:</strong> SpamGram never reads or transmits your X cookies, login credentials, direct messages, bookmarks, browsing history outside <code>x.com</code>, or personal identity.</li>
    <li><strong>Optional Pangram API key (BYOK):</strong> If you choose to enter your own Pangram API key in the extension popup, it is stored locally in your browser's <code>chrome.storage.local</code>. When you click <strong>Pangram</strong> on a scored post, the extension forwards your API key and that post's cleaned text over HTTPS to the SpamGram proxy, which submits the check to Pangram's API and returns the result. The server does not log, cache, or persist your Pangram API key.</li>
  </ul>

  <h2>3. How Data Is Used &amp; Retained</h2>
  <ul>
    <li><strong>Single purpose only:</strong> Post text is processed solely to compute AI-detection scores and span highlights for display in the extension.</li>
    <li><strong>No model training or user tracking:</strong> The public SpamGram server does <strong>not</strong> log your browsing activity, does <strong>not</strong> store user-submitted posts for model training, and does <strong>not</strong> sell or share data for advertising or analytics.</li>
    <li><strong>Short-lived in-memory caching:</strong> To reduce latency and duplicate inference on widely viewed public posts, computed scores for public posts may be held temporarily in server memory (up to 24 hours, evicted automatically on restart or capacity limit) and in your browser's session storage (cleared when you close your browser or click <em>Clear session cache</em>).</li>
    <li><strong>Upstream inference providers:</strong> To run the AI-detection model, the SpamGram server forwards tokenized post text to its configured inference provider (such as CoreWeave Forge or Thinking Machines). If you invoke an optional Pangram comparison with your own key, the cleaned post text is forwarded to Pangram (<code>text.external-api.pangram.com</code>).</li>
  </ul>

  <h2>4. Limited Use Compliance</h2>
  <p>SpamGram's use of information received from Google APIs and browser content adheres to the <a href="https://developer.chrome.com/docs/webstore/program-policies/limited-use/">Chrome Web Store User Data Policy</a>, including the Limited Use requirements.</p>

  <h2>5. Controls &amp; Contact</h2>
  <p>You can toggle automatic scoring off at any time in the extension popup to switch to click-to-score mode, clear your local session cache, or remove your optional Pangram API key. Questions or privacy requests can be submitted via <a href="https://github.com/corbt/spamgram/issues">GitHub Issues</a> or emailed to <a href="mailto:kyle+spamgram@corbt.com">kyle+spamgram@corbt.com</a>.</p>
</body>
</html>
"""
