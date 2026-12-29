const $ = (id) => document.getElementById(id);

const sendBg = (msg) =>
  new Promise((resolve) => {
    chrome.runtime.sendMessage(msg, (resp) => {
      if (chrome.runtime.lastError) return resolve({ ok: false, error: chrome.runtime.lastError.message });
      resolve(resp ?? { ok: false });
    });
  });

const refreshHealth = async () => {
  const pill = $('status-pill');
  pill.dataset.state = 'loading';
  pill.textContent = 'Checking…';

  const res = await sendBg({ type: 'spamgram-health' });
  if (res?.ok && res.data?.ok) {
    pill.dataset.state = 'online';
    pill.textContent = 'Connected';
  } else {
    pill.dataset.state = 'offline';
    pill.textContent = 'Offline';
  }
};

const refreshStats = async () => {
  const res = await sendBg({ type: 'spamgram-stats' });
  const tweets = res?.ok ? res.tweetsScored ?? 0 : 0;
  const accounts = res?.ok ? res.accountsSeen ?? 0 : 0;
  $('stats-val').textContent = `${tweets} post${tweets === 1 ? '' : 's'} · ${accounts} account${accounts === 1 ? '' : 's'}`;
};

const showPangramMsg = (text) => {
  const el = $('pangram-msg');
  el.textContent = text;
  el.hidden = !text;
};

const refreshConfig = async () => {
  const cfg = await sendBg({ type: 'spamgram-config' });
  if (cfg?.ok) {
    $('auto-score-toggle').checked = cfg.autoScore !== false;
    if (cfg.privacyUrl) $('privacy-link').href = cfg.privacyUrl;
    if (cfg.hasPangramKey) {
      $('pangram-key').placeholder = 'Saved locally (enter a new key to replace)';
      showPangramMsg('Pangram API key saved locally.');
    } else {
      $('pangram-key').placeholder = 'Enter your Pangram API key';
    }
  }
};

$('auto-score-toggle').addEventListener('change', async (e) => {
  await chrome.storage.local.set({ sgAutoScore: !!e.target.checked });
});

$('recheck-btn').addEventListener('click', () => {
  refreshHealth();
  refreshStats();
});

$('clear-btn').addEventListener('click', async () => {
  await sendBg({ type: 'spamgram-clear-cache' });
  refreshStats();
});

$('save-pangram-btn').addEventListener('click', async () => {
  const raw = $('pangram-key').value.trim();
  if (!raw) {
    showPangramMsg('Enter a Pangram API key, or click Remove key to clear it.');
    return;
  }
  if (raw.length < 8 || /\s/.test(raw)) {
    showPangramMsg('That does not look like a valid API key.');
    return;
  }
  await chrome.storage.local.set({ sgPangramApiKey: raw });
  $('pangram-key').value = '';
  $('pangram-key').placeholder = 'Saved locally (enter a new key to replace)';
  showPangramMsg('Saved locally in Chrome.');
});

$('clear-pangram-btn').addEventListener('click', async () => {
  await chrome.storage.local.remove('sgPangramApiKey');
  $('pangram-key').value = '';
  $('pangram-key').placeholder = 'Enter your Pangram API key';
  showPangramMsg('Pangram API key removed.');
});

refreshConfig();
refreshStats();
refreshHealth();
