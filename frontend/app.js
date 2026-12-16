'use strict';

const $ = (id) => document.getElementById(id);
const API_BASE = window.location.origin;
const MAX_MESSAGE_CHARS = 4000;
const MAX_HISTORY_MESSAGES = 20;
const MAX_HISTORY_CONTENT_CHARS = 20000;
const fileInput = $('pdf-upload');
const dropZone = $('drop-zone');
const chatInput = $('chat-input');
const sendBtn = $('send-btn');
const chatBox = $('chat-box');
const panel = $('panel');
const options = $('options');
const names = { coding: 'Textbook', novel: 'Novel', manga: 'Manga & comics' };
const modes = Object.fromEntries(
  Object.keys(names).map((name) => [
    name,
    {
      log: element('div', 'mode-log'),
      history: [],
      doc: null,
      generation: 0,
      draft: '',
      pending: false,
      uploading: false,
      successMsg: '',
      transcript: [],
    },
  ]),
);
let currentMode = 'coding';
let settings = {};
let requestedMode = null;
let revision = 0;
let viewVersion = 0;
let libraryTimer;
const libraryIntro = $('library-status').textContent;
let memoryToken = '';
let readerRequest = 0;
let searchRequest = 0;

function icon(name) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('class', 'glyph');
  svg.setAttribute('aria-hidden', 'true');
  const use = document.createElementNS(svg.namespaceURI, 'use');
  use.setAttribute('href', '#i-' + name);
  svg.append(use);
  return svg;
}
function button(text, handler, style = 'outline') {
  const btn = element('button', style, text);
  btn.type = 'button';
  btn.addEventListener('click', handler);
  return btn;
}
function notice(text = '') {
  $('notice').textContent = text;
  $('notice').hidden = !text;
}
function dialog(title, ...nodes) {
  $('panel-title').textContent = title;
  options.replaceChildren(...nodes);
  if (!panel.open) panel.showModal();
}
function accessToken() {
  return new Promise((resolve) => {
    const field = element('input');
    field.type = 'password';
    field.placeholder = 'App access token';
    field.setAttribute('aria-label', 'App access token');
    const submit = () => panel.close(field.value.trim() ? 'submit' : '');
    field.onkeydown = (e) => {
      if (e.key === 'Enter') submit();
    };
    panel.returnValue = '';
    panel.addEventListener(
      'close',
      () => {
        resolve(panel.returnValue === 'submit' ? field.value.trim() : '');
        field.value = '';
      },
      { once: true },
    );
    dialog(
      'Unlock DocMind',
      element('p', '', 'Enter the shared app token for this tab. Never enter a Gemini key here.'),
      field,
      button('Unlock', submit, 'primary'),
    );
    field.focus();
  });
}

async function api(path, options = {}, mayPrompt = true) {
  const headers = { ...options.headers };
  if (memoryToken) headers.Authorization = `Bearer ${memoryToken}`;
  const response = await fetch(API_BASE + path, { ...options, headers, redirect: 'error' });
  if (response.status === 401 && mayPrompt) {
    memoryToken = await accessToken();
    if (memoryToken) return api(path, options, false);
  }
  const data = await response.json().catch(() => ({ error: 'Invalid server response.' }));
  if (!response.ok || data.error) {
    const error = new Error(data.error || `The server returned HTTP ${response.status}.`);
    error.status = response.status;
    throw error;
  }
  return data;
}
function describeError(error) {
  return error instanceof TypeError
    ? 'Cannot reach DocMind. Check the server and retry.'
    : error.message;
}
function json(data) {
  return { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) };
}
function endpoint(mode) {
  return '/api/documents/' + mode + '/' + modes[mode].doc.document_id;
}
// ----- Rendering -----------------------------------------------------------
const SANITIZE_OPTIONS = {
  // Allow ordinary Markdown, never media, forms, inline styles or event handlers.
  ALLOWED_TAGS: [
    'a',
    'p',
    'br',
    'strong',
    'em',
    'del',
    'blockquote',
    'pre',
    'code',
    'ul',
    'ol',
    'li',
    'h1',
    'h2',
    'h3',
    'h4',
    'h5',
    'h6',
    'table',
    'thead',
    'tbody',
    'td',
    'th',
    'tr',
    'hr',
  ],
  ALLOWED_ATTR: ['class', 'href', 'title'],
  ALLOW_DATA_ATTR: false,
  ALLOW_ARIA_ATTR: false,
  RETURN_DOM_FRAGMENT: true,
};

function renderMarkdown(text) {
  const fragment = DOMPurify.sanitize(marked.parse(String(text)), SANITIZE_OPTIONS);

  fragment.querySelectorAll('[class]').forEach((element) => {
    const language = element.tagName === 'CODE' && /(?:^|\s)(language-[\w+-]+)/.exec(element.className);
    if (language) element.className = language[1];
    else element.removeAttribute('class');
  });
  fragment.querySelectorAll('a[href]').forEach((link) => {
    if (!/^https?:\/\//i.test(link.getAttribute('href'))) {
      link.removeAttribute('href');
      return;
    }
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
  });
  fragment.querySelectorAll('pre > code').forEach(decorateCodeBlock);
  return fragment;
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function decorateCodeBlock(code) {
  const requested = code.className.replace('language-', '');
  const raw = code.textContent;
  let label = 'plaintext';
  if (raw.length < 30000 && requested && window.hljs.getLanguage(requested)) {
    label = requested;
    code.innerHTML = window.hljs.highlight(raw, { language: requested }).value;
  }
  code.classList.add('hljs');

  const container = element('div', 'code-container');
  const header = element('div', 'code-header');
  const button = element('button', 'copy-btn', 'Copy');
  button.type = 'button';
  button.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(raw);
      button.textContent = 'Copied!';
    } catch {
      button.textContent = 'Copy failed';
    }
    setTimeout(() => {
      button.textContent = 'Copy';
    }, 2000);
  });
  header.append(element('span', 'lang-label', label), button);

  const pre = code.parentElement;
  pre.replaceWith(container);
  container.append(header, pre);
}

function setTheme(dark) {
  document.documentElement.dataset.theme = dark ? 'dark' : 'light';
  $('theme').replaceChildren(icon(dark ? 'sun' : 'moon'));
  $('theme').setAttribute('aria-pressed', String(dark));
  try {
    localStorage.setItem('docmind-theme', dark ? 'dark' : 'light');
  } catch {
    /* Private browsing */
  }
}
let chosen;
try {
  chosen = localStorage.getItem('docmind-theme');
} catch {
  /* Use system theme */
}
setTheme(chosen ? chosen === 'dark' : window.matchMedia?.('(prefers-color-scheme: dark)').matches);
$('theme').onclick = () => setTheme(document.documentElement.dataset.theme !== 'dark');
$('settings').onclick = () => {
  dialog(
    'Settings',
    element('h3', '', 'Appearance'),
    button('Switch light / dark theme', () => $('theme').click()),
    element('h3', '', 'Processing'),
    element(
      'p',
      '',
      [
        settings.llm_configured
          ? 'Gemini key configured. Requests may use billable quota.'
          : 'Gemini unavailable. Page lookup and search work locally.',
        settings.local_ocr
          ? 'Local scan OCR enabled (' + settings.ocr_language + ').'
          : 'Local scan OCR disabled.',
        'Text embeddings run on your CPU. Gemini receives AI questions and relevant text. Only optional Gemini OCR sends comic images. Chat stays in this tab until you clear it or reload.',
      ].join(' '),
    ),
    button('Refresh library', () => {
      panel.close();
      home();
    }),
  );
};

function metadata(doc) {
  const fields = [doc.page_count + ' ' + (doc.page_count === 1 ? 'page' : 'pages')];
  if (doc.byte_count)
    fields.push(
      doc.byte_count < 1048576
        ? Math.ceil(doc.byte_count / 1024) + ' KB'
        : (doc.byte_count / 1048576).toFixed(1) + ' MB',
    );
  if (doc.indexed_at)
    fields.push(
      new Date(doc.indexed_at).toLocaleDateString(undefined, {
        month: 'short',
        day: 'numeric',
        year: 'numeric',
      }),
    );
  return fields.join('  ·  ');
}
function renderControls() {
  const state = modes[currentMode];
  $('upload-status').classList.toggle('hidden', !state.uploading);
  renderProgress(state);
  $('upload-success').classList.toggle('hidden', state.uploading || !state.successMsg);
  $('success-text').textContent = state.successMsg;
  sendBtn.disabled = state.pending || state.uploading;
  $('summary').disabled = sendBtn.disabled || !settings.llm_configured;
  $('clear').disabled = !state.log.childElementCount || state.pending;
  $('export').disabled = !state.transcript.length;
  $('manage').disabled = state.uploading;
  const empty = !state.log.childElementCount;
  $('starters').hidden = !empty;
  chatBox.hidden = empty;
  $('suggest').hidden = !settings.llm_configured;
  $('suggest').disabled = state.uploading;
  $('suggest').textContent = {
    coding: 'Explain a concept',
    novel: 'Meet the characters',
    manga: 'Explore the dialogue',
  }[currentMode];
  $('choose').disabled = !settings.max_upload_bytes;
  $('workspace').setAttribute('aria-busy', String(state.uploading));
  $('count').textContent = Object.values(modes).filter((s) => s.doc).length + ' of 3 in use';
  document.querySelectorAll('.mode-btn').forEach((btn) => {
    const item = modes[btn.dataset.mode];
    const doc = item.doc;
    btn.disabled = item.uploading || !settings.max_upload_bytes;
    btn.querySelector('.description').textContent = doc?.filename || btn.dataset.description;
    btn.querySelector('.metadata').textContent = doc ? metadata(doc) : '';
    btn
      .querySelector('.action')
      .replaceChildren(
        icon(doc ? 'next' : 'plus'),
        item.uploading ? 'Processing…' : doc ? 'Open workspace' : 'Add PDF',
      );
  });
  if (state.doc) {
    $('filename').textContent = state.doc.filename;
    $('metadata').textContent = metadata(state.doc);
    $('doc-icon').dataset.type = currentMode;
    $('doc-icon').replaceChildren(icon(currentMode));
    $('warnings').textContent = (state.doc.warnings || []).join(' ');
    $('hint').textContent = settings.llm_configured
      ? 'Check AI answers against the source pages.'
      : 'Gemini is off. Try “page 1” or “page 2 line 3”.';
  }
}
function renderProgress(state) {
  const status = $('upload-status');
  const bar = status.querySelector('progress');
  status.querySelector('span').textContent = state.progress || '';
  if (state.total > 0) {
    bar.max = state.total;
    bar.value = state.done;
  } else {
    bar.removeAttribute('value');
  }
}
function closeReader() {
  readerRequest++;
  searchRequest++;
  $('reader').hidden = true;
  $('page-text').replaceChildren();
  $('hits').replaceChildren();
  $('term').value = '';
}
function setMode(mode) {
  viewVersion++;
  const old = modes[currentMode];
  old.draft = chatInput.value;
  currentMode = mode;
  const state = modes[mode];
  chatInput.value = state.draft;
  closeReader();
  notice();
  $('library').hidden = !!state.doc;
  $('workspace').hidden = !state.doc;
  chatBox.replaceChildren(state.log);
  renderControls();
  chatBox.scrollTop = chatBox.scrollHeight;
}
function reset(mode, doc) {
  const state = modes[mode];
  state.generation++;
  state.doc = doc;
  state.log.replaceChildren();
  state.history = [];
  state.transcript = [];
  state.pending = false;
  state.draft = '';
  state.successMsg = '';
  if (mode === currentMode) {
    chatInput.value = '';
    closeReader();
    if (!doc) {
      $('workspace').hidden = true;
      $('library').hidden = false;
    }
  }
}
function libraryStatus(state = '') {
  clearTimeout(libraryTimer);
  const status = $('library-status');
  const loading = state === 'loading';
  $('refresh').disabled = loading;
  $('refresh').setAttribute('aria-busy', String(loading));
  status.dataset.state = state;
  if (loading) status.textContent = 'Refreshing library…';
  else if (state === 'ready') {
    status.textContent = 'Library refreshed. ' + $('count').textContent + '.';
    libraryTimer = setTimeout(() => libraryStatus(), 4000);
  } else status.textContent = libraryIntro;
}
function invalidateLibrary() {
  revision++;
  libraryStatus();
}
async function loadDocuments(showResult = false) {
  const ticket = ++revision;
  libraryStatus('loading');
  try {
    const docs = await api('/api/documents');
    if (ticket !== revision) return;
    for (const mode of Object.keys(names)) {
      const info = docs[mode] || null;
      if (modes[mode].doc?.document_id !== info?.document_id) reset(mode, info);
      else modes[mode].doc = info;
    }
    renderControls();
    const capabilities = await api('/api/settings');
    if (ticket !== revision) return;
    settings = capabilities;
    $('health').textContent = settings.llm_configured ? 'Gemini configured' : 'Local only';
    $('health').className = 'connected';
    $('limit').textContent =
      'Up to ' +
      Math.floor(settings.max_upload_bytes / 1048576) +
      ' MB per PDF · ' +
      settings.max_pdf_pages.toLocaleString() +
      ' pages';
    renderControls();
    libraryStatus(showResult ? 'ready' : '');
  } catch (error) {
    if (ticket !== revision) return;
    libraryStatus();
    $('health').textContent = 'Disconnected';
    $('health').className = '';
    notice(describeError(error));
  }
}
function home() {
  viewVersion++;
  $('workspace').hidden = true;
  $('library').hidden = false;
  closeReader();
  notice();
  $('library-title').focus({ preventScroll: true });
  document.body.scrollIntoView?.();
  loadDocuments(true);
}
$('home').onclick = $('brand').onclick = home;
$('refresh').onclick = () => {
  notice();
  loadDocuments(true);
};

function messageShell(isUser) {
  const message = element('div', 'message ' + (isUser ? 'user-msg' : 'system-msg'));
  const bubble = element('div', 'msg-bubble');
  if (!isUser) message.append(element('strong', 'author', 'DocMind'));
  message.append(bubble);
  return { message, bubble };
}
function append(mode, node) {
  const log = modes[mode].log;
  log.appendChild(node);
  while (log.childElementCount > 80) log.firstChild.remove();
  if (mode === currentMode) {
    const last = log.lastElementChild;
    chatBox.scrollTop = Math.min(
      chatBox.scrollHeight,
      chatBox.scrollTop + last.getBoundingClientRect().top - chatBox.getBoundingClientRect().top - 15,
    );
  }
}
function addMessage(mode, text, { isUser = false, sources = [], cited_pages = [], error = false } = {}) {
  const { message, bubble } = messageShell(isUser);
  if (isUser || error || !window.DOMPurify || !window.marked || !window.hljs) {
    bubble.appendChild(element('div', 'plain-text', text));
  } else bubble.appendChild(renderMarkdown(text));
  if (sources.length) {
    const pages = cited_pages.length ? cited_pages : sources;
    const label = cited_pages.length
      ? 'Cited pages: '
      : text.startsWith('Page ') && text.includes(', extracted ')
        ? 'Quoted pages: '
        : 'Context pages: ';
    const links = element('div', 'sources', label);
    for (const page of pages) links.append(button(String(page), () => readPage(page), 'source'));
    bubble.append(links);
  }
  append(mode, message);
}
function clip(text) {
  return Array.from(text).slice(0, MAX_HISTORY_CONTENT_CHARS).join('');
}
async function sendMessage() {
  const mode = currentMode,
    state = modes[mode],
    text = chatInput.value.trim();
  if (!text || state.pending || state.uploading || !state.doc) return;
  if (Array.from(text).length > MAX_MESSAGE_CHARS) {
    notice('Messages are limited to 4000 characters.');
    return;
  }
  notice();
  addMessage(mode, text, { isUser: true });
  chatInput.value = '';
  const loading = messageShell(false);
  loading.message.classList.add('loading');
  loading.bubble.textContent = text.includes('entire document')
    ? 'Reading sections and preparing a summary…'
    : 'Finding relevant passages…';
  append(mode, loading.message);
  const generation = state.generation;
  state.pending = true;
  renderControls();
  try {
    const data = await api(
      '/api/chat',
      json({
        message: text,
        book_type: mode,
        document_id: state.doc.document_id,
        history: state.history,
      }),
    );
    loading.message.remove();
    if (generation !== state.generation) return;
    if (data.document_id && data.document_id !== state.doc.document_id)
      throw new Error('The document changed. Refresh the library.');
    addMessage(mode, data.answer, data);
    state.transcript.push({ text, answer: data.answer, pages: data.cited_pages || data.sources || [] });
    if (state.transcript.length > 40) state.transcript.shift();
    state.history.push(
      { role: 'user', content: text },
      { role: 'assistant', content: clip(data.answer) },
    );
    state.history.splice(0, state.history.length - MAX_HISTORY_MESSAGES);
  } catch (error) {
    loading.message.remove();
    if (generation !== state.generation) return;
    addMessage(mode, describeError(error), { error: true });
    if (error.status === 409) {
      await loadDocuments();
      notice(describeError(error));
    }
  } finally {
    if (generation === state.generation) state.pending = false;
    renderControls();
  }
}
sendBtn.onclick = sendMessage;
chatInput.onkeydown = (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    sendMessage();
  }
};
$('preview').onclick = () => readPage(1);
$('search').onclick = () => $('inspect').click();
$('suggest').onclick = () => {
  const prompts = {
    coding: 'Explain one central concept with an example from the document.',
    novel: 'Who are the main characters and how are they connected?',
    manga: 'What does the dialogue reveal about the characters?',
  };
  if (!chatInput.value.trim()) chatInput.value = prompts[currentMode];
  chatInput.focus();
};
$('summary').onclick = () => {
  const draft = chatInput.value;
  chatInput.value = 'Summarize the entire document. Organize the key points by section and cite pages.';
  sendMessage();
  chatInput.value = draft;
};
$('clear').onclick = () => {
  dialog(
    'Clear conversation?',
    element('p', '', 'Remove the chat from this tab and keep the indexed document.'),
    button(
      'Clear chat',
      () => {
        panel.close();
        reset(currentMode, modes[currentMode].doc);
        renderControls();
      },
      'danger',
    ),
  );
};
$('export').onclick = () => {
  const state = modes[currentMode];
  const parts = state.transcript.map(
    (t) =>
      '## ' + t.text + '\n\n' + t.answer + (t.pages.length ? '\n\nPages ' + t.pages.join(', ') : ''),
  );
  const url = URL.createObjectURL(
    new Blob([['# ' + state.doc.filename, ...parts].join('\n\n')], { type: 'text/markdown' }),
  );
  const a = element('a');
  a.href = url;
  a.download = 'DocMind-chat.md';
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};

function choose(mode = null) {
  requestedMode = mode;
  fileInput.click();
}
$('choose').onclick = () => choose();
for (const btn of document.querySelectorAll('.mode-btn')) {
  const mode = btn.dataset.mode;
  btn.dataset.description = btn.querySelector('.description').textContent;
  btn.onclick = () => {
    setMode(mode);
    if (!modes[mode].doc) choose(mode);
  };
}
function prepare(file, mode) {
  notice();
  if (!settings.max_upload_bytes) return notice('Refresh the library to connect before uploading.');
  if (!file.name.toLowerCase().endsWith('.pdf') || !file.size)
    return notice('Choose a non-empty PDF file.');
  if (file.size > settings.max_upload_bytes) return notice('This PDF exceeds the upload limit.');
  const picker = element('select');
  picker.setAttribute('aria-label', 'Workspace');
  for (const key of Object.keys(names)) picker.add(new Option(names[key], key));
  picker.value = mode || ['coding', 'novel'].find((key) => !modes[key].doc) || 'coding';
  const password = element('input');
  password.type = 'password';
  password.placeholder = 'PDF password (if required)';
  password.setAttribute('aria-label', 'PDF password');
  password.autocomplete = 'off';
  password.maxLength = 256;
  const privacy = element('p', '', 'Extracted text is saved locally without the PDF password.');
  privacy.hidden = true;
  password.oninput = () => { privacy.hidden = !password.value; };
  panel.addEventListener('close', () => { password.value = ''; }, { once: true });
  const ocr = element('select');
  ocr.setAttribute('aria-label', 'Text recognition');
  ocr.add(new Option('Automatic · text and scans', 'auto'));
  ocr.add(new Option('OCR every page · slower', 'all'));
  const comicEngine = element('select');
  comicEngine.setAttribute('aria-label', 'Comic processing');
  comicEngine.add(new Option(settings.local_ocr ? 'Fast local OCR · all pages' : 'Local · selectable text only', 'local'));
  if (settings.llm_configured)
    comicEngine.add(new Option('Gemini dialogue · slower, may cost money', 'gemini'));
  const warning = element('p');
  const submit = button(
    'Upload',
    () => {
      const secret = password.value;
      password.value = '';
      panel.close();
      if (modes[picker.value].doc?.document_id !== shownVersion) {
        notice('Workspace changed. Choose the file again to review replacement.');
        return;
      }
      setMode(picker.value);
      uploadFile(file, picker.value, secret, !ocr.hidden && ocr.value === 'all', comicEngine.value);
    },
    'primary',
  );
  let shownVersion;
  picker.onchange = () => {
    const state = modes[picker.value];
    shownVersion = state.doc?.document_id;
    const manga = picker.value === 'manga';
    ocr.hidden = manga || !settings.local_ocr;
    comicEngine.hidden = !manga;
    if (!manga) comicEngine.value = 'local';
    let info = 'Selectable text only. Enable local OCR for scans.';
    if (manga && comicEngine.value === 'gemini') {
      info = 'Gemini receives up to ' + settings.max_manga_pages +
        ' page images. This can take several minutes and use billable quota.';
    } else if (settings.local_ocr) {
      info = manga
        ? 'Reads the whole comic on this computer (' + settings.ocr_language +
          '). Stylized lettering and reading order may be inaccurate.'
        : 'Local OCR (' + settings.ocr_language + ') reads scans. For garbled text, try OCR on every page.';
    }
    warning.textContent =
      info + (state.doc ? ' A new index replaces ' + state.doc.filename + ' and clears its chat.' : '');
    submit.textContent = state.doc ? 'Replace PDF' : 'Upload PDF';
    submit.disabled = state.uploading;
  };
  comicEngine.onchange = picker.onchange;
  picker.onchange();
  dialog(
    'Choose a workspace',
    element('strong', 'selected-file', file.name),
    picker, ocr, comicEngine, password, privacy, warning, submit,
  );
}
fileInput.onchange = () => {
  const [file] = fileInput.files;
  if (file) prepare(file, requestedMode);
  fileInput.value = '';
};
dropZone.ondragover = (e) => {
  e.preventDefault();
  dropZone.classList.add('dragover');
};
dropZone.ondragleave = () => dropZone.classList.remove('dragover');
dropZone.ondrop = (e) => {
  e.preventDefault();
  dropZone.classList.remove('dragover');
  if (e.dataTransfer.files.length !== 1) return notice('Drop one PDF at a time.');
  prepare(e.dataTransfer.files[0], null);
};
async function uploadFile(file, mode, password, forceOCR, comicEngine) {
  const state = modes[mode];
  if (state.uploading) return;
  const uploadView = viewVersion;
  invalidateLibrary();
  const form = new FormData();
  form.append('file', file);
  form.append('book_type', mode);
  if (mode === 'manga') form.append('manga_engine', comicEngine);
  if (password) form.append('password', password);
  if (forceOCR) form.append('force_ocr', 'true');
  form.append('expected', state.doc?.document_id || 'empty');
  state.uploading = true;
  state.total = 0;
  state.progress = 'Uploading ' + file.name + '…';
  let active = true;
  let timer;
  const poll = async () => {
    try {
      const { stage, done, total } = await api('/api/progress/' + mode, {}, false);
      if (stage && active) {
        state.progress = stage;
        state.done = done;
        state.total = total;
        if (mode === currentMode) renderProgress(state);
      }
    } catch {
      /* Upload result is authoritative. */
    }
    if (active) timer = setTimeout(poll, 1000);
  };
  timer = setTimeout(poll, 350);
  renderControls();
  try {
    const data = await api('/api/upload', { method: 'POST', body: form });
    const hadContext = state.history.length > 0 || state.pending;
    invalidateLibrary();
    const reused = data.reused && state.doc?.document_id === data.document.document_id;
    if (reused) state.doc = data.document;
    else reset(mode, data.document);
    state.successMsg = data.message;
    if (hadContext && !reused) addMessage(mode, 'Earlier context was cleared. This is a new document.');
    if (viewVersion === uploadView) setMode(mode);
    setTimeout(() => {
      if (state.doc?.document_id === data.document.document_id) {
        state.successMsg = '';
        renderControls();
      }
    }, 5000);
  } catch (error) {
    if (error.status === 409) await loadDocuments();
    notice('Upload failed (' + mode + '). ' + describeError(error));
  } finally {
    active = false;
    clearTimeout(timer);
    state.uploading = false;
    renderControls();
  }
}
$('manage').onclick = () => {
  const mode = currentMode,
    doc = modes[mode].doc;
  const remove = button(
    'Delete PDF',
    () => {
      dialog(
        'Delete document?',
        element(
          'p',
          '',
          'Remove ' + doc.filename + ' and its index from this workspace? This cannot be undone.',
        ),
        button(
          'Delete permanently',
          async () => {
            panel.close();
            try {
              await api('/api/documents/' + mode + '/' + doc.document_id, { method: 'DELETE' });
              reset(mode, null);
              home();
            } catch (error) {
              notice(describeError(error));
            }
          },
          'danger',
        ),
      );
    },
    'danger',
  );
  dialog(
    'Manage document',
    element('strong', 'selected-file', doc.filename),
    element('p', '', metadata(doc)),
    element(
      'p',
      '',
      doc.processed_pages
        ? doc.processed_pages + ' pages processed · ' + doc.text_pages + ' with text'
        : 'Previously indexed document',
    ),
    button('Replace PDF', () => {
      panel.close();
      choose(mode);
    }),
    remove,
  );
};
async function readPage(number) {
  const doc = modes[currentMode].doc;
  if (!doc || !Number.isInteger(number) || number < 1 || number > doc.page_count) return;
  const ticket = ++readerRequest;
  $('reader').hidden = false;
  $('page').max = String(doc.page_count);
  $('page').value = number;
  $('total').textContent = 'of ' + doc.page_count;
  $('prev').disabled = number === 1;
  $('next').disabled = number === doc.page_count;
  const target = $('page-text');
  target.textContent = 'Loading page…';
  try {
    const data = await api(endpoint(currentMode) + '/pages/' + number);
    if (ticket !== readerRequest) return;
    target.textContent =
      data.text === null
        ? 'This page was outside the processing limit.'
        : data.text || 'No readable text on this page.';
    target.scrollTop = 0;
  } catch (error) {
    if (ticket === readerRequest) target.textContent = describeError(error);
  }
}
$('inspect').onclick = () => {
  readPage(1);
  $('term').focus();
};
$('close-reader').onclick = closeReader;
$('pager').onsubmit = (e) => {
  e.preventDefault();
  readPage(Number($('page').value));
};
$('prev').onclick = () => readPage(Number($('page').value) - 1);
$('next').onclick = () => readPage(Number($('page').value) + 1);
$('find').onsubmit = async (e) => {
  e.preventDefault();
  const term = $('term').value.trim();
  if (!term) return;
  const ticket = ++searchRequest;
  const hits = $('hits');
  hits.textContent = 'Searching…';
  try {
    const data = await api(endpoint(currentMode) + '/search', json({ term }));
    if (ticket !== searchRequest) return;
    hits.textContent =
      data.matches.length === 50
        ? 'First 50 matching pages'
        : data.matches.length
          ? ''
          : 'No matching pages.';
    for (const hit of data.matches)
      hits.append(button('Page ' + hit.page + ' · ' + hit.snippet, () => readPage(hit.page), 'hit'));
  } catch (error) {
    if (ticket === searchRequest) hits.textContent = describeError(error);
  }
};
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && !panel.open) closeReader();
});
setMode('coding');
loadDocuments();
$('notice').onclick = () => notice();
