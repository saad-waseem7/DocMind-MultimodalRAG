'use strict';

const API_BASE = window.location.origin;
// These limits mirror backend/main.py.
const MAX_MESSAGE_CHARS = 4000;
const MAX_HISTORY_MESSAGES = 20;
const MAX_HISTORY_CONTENT_CHARS = 20000;
const TOKEN_KEY = 'docmind-token';

const fileInput = document.getElementById('pdf-upload');
const dropZone = document.getElementById('drop-zone');
const uploadStatus = document.getElementById('upload-status');
const uploadSuccess = document.getElementById('upload-success');
const successText = document.getElementById('success-text');
const chatInput = document.getElementById('chat-input');
const sendBtn = document.getElementById('send-btn');
const chatBox = document.getElementById('chat-box');

// Each mode owns its DOM log, so a late response is appended to the mode that asked
// for it, never to whichever tab happens to be open.
const welcome = chatBox.querySelector('.message');
const modes = Object.fromEntries(['coding', 'novel', 'manga'].map((name) => {
    const log = document.createElement('div');
    log.className = 'mode-log';
    log.dataset.mode = name;
    log.appendChild(welcome.cloneNode(true));
    return [name, {
        log, history: [], successMsg: '', uploading: false, pending: false, generation: 0,
    }];
}));
let currentMode = 'coding';
chatBox.replaceChildren(modes[currentMode].log);

function renderControls() {
    const state = modes[currentMode];
    uploadStatus.classList.toggle('hidden', !state.uploading);
    uploadSuccess.classList.toggle('hidden', state.uploading || !state.successMsg);
    successText.textContent = state.successMsg;
    sendBtn.disabled = state.pending || state.uploading;
}

function setMode(mode) {
    if (!Object.hasOwn(modes, mode)) return;
    currentMode = mode;
    document.querySelectorAll('.mode-btn').forEach((button) => {
        button.classList.toggle('active', button.dataset.mode === mode);
    });
    chatBox.replaceChildren(modes[mode].log);
    renderControls();
    chatBox.scrollTop = chatBox.scrollHeight;
}

// ----- API -----------------------------------------------------------------
function storedToken() {
    try {
        return window.sessionStorage.getItem(TOKEN_KEY) || '';
    } catch {
        return '';
    }
}

let memoryToken = storedToken();

async function api(path, options = {}, mayPrompt = true) {
    const headers = { ...options.headers };
    if (memoryToken) headers.Authorization = `Bearer ${memoryToken}`;
    const response = await fetch(`${API_BASE}${path}`, { ...options, headers });

    if (response.status === 401 && mayPrompt) {
        const entered = window.prompt('This server requires an access token:');
        if (entered) {
            memoryToken = entered.trim();
            try {
                window.sessionStorage.setItem(TOKEN_KEY, memoryToken);
            } catch {
                // Storage can be unavailable; the token then lasts until reload.
            }
            return api(path, options, false);
        }
    }

    let data;
    try {
        data = await response.json();
    } catch {
        data = {};
    }
    if (!response.ok || data.error) {
        throw new Error(data.error || `The server returned HTTP ${response.status}.`);
    }
    return data;
}

function describeError(error) {
    // fetch() rejects with TypeError when the server cannot be reached.
    return error instanceof TypeError
        ? 'Failed to connect to the server. Is the backend running?'
        : error.message;
}

// ----- Rendering -----------------------------------------------------------
const SANITIZE_OPTIONS = {
    USE_PROFILES: { html: true },
    // No images or other auto-loading content: a hostile document could otherwise make
    // the model emit a URL that leaks data as soon as it is rendered.
    FORBID_TAGS: [
        'img', 'picture', 'source', 'video', 'audio', 'track', 'style', 'form', 'input',
        'button', 'textarea', 'select', 'dialog', 'iframe', 'map', 'area',
    ],
    FORBID_ATTR: ['style', 'id', 'name', 'background', 'poster'],
    RETURN_DOM_FRAGMENT: true,
};

function renderMarkdown(text) {
    const fragment = DOMPurify.sanitize(marked.parse(String(text)), SANITIZE_OPTIONS);

    fragment.querySelectorAll('[class]').forEach((element) => {
        const language = element.tagName === 'CODE'
            && /(?:^|\s)(language-[\w+-]+)/.exec(element.className);
        if (language) element.className = language[1];
        else element.removeAttribute('class');
    });
    fragment.querySelectorAll('a[href]').forEach((link) => {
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
    if (requested && window.hljs.getLanguage(requested)) {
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
        setTimeout(() => { button.textContent = 'Copy'; }, 2000);
    });
    header.append(element('span', 'lang-label', label), button);

    const pre = code.parentElement;
    pre.replaceWith(container);
    container.append(header, pre);
}

function messageShell(isUser) {
    const message = element('div', `message ${isUser ? 'user-msg' : 'system-msg'}`);
    const avatar = element('div', 'avatar');
    avatar.appendChild(element('i', `fa-solid ${isUser ? 'fa-user' : 'fa-robot'}`));
    const bubble = element('div', 'msg-bubble');
    message.append(avatar, bubble);
    return { message, bubble };
}

function append(mode, node) {
    modes[mode].log.appendChild(node);
    if (mode === currentMode) chatBox.scrollTop = chatBox.scrollHeight;
}

function addMessage(mode, text, { isUser = false, sources = [] } = {}) {
    const { message, bubble } = messageShell(isUser);
    if (isUser) bubble.appendChild(element('div', 'plain-text', text));
    else bubble.appendChild(renderMarkdown(text));
    if (sources.length) {
        const label = `Source pages (PDF viewer): ${sources.join(', ')}`;
        bubble.appendChild(element('div', 'sources', label));
    }
    append(mode, message);
}

// ----- Chat ----------------------------------------------------------------
function clip(text) {
    // Cut by code points so that a surrogate pair is never split.
    return Array.from(text).slice(0, MAX_HISTORY_CONTENT_CHARS).join('');
}

async function sendMessage() {
    const mode = currentMode;
    const state = modes[mode];
    const text = chatInput.value.trim();
    if (!text || state.pending || state.uploading) return;
    if (Array.from(text).length > MAX_MESSAGE_CHARS) {
        window.alert(`Messages are limited to ${MAX_MESSAGE_CHARS} characters.`);
        return;
    }

    addMessage(mode, text, { isUser: true });
    chatInput.value = '';
    const loading = messageShell(false);
    loading.message.classList.add('loading');
    loading.bubble.appendChild(element('div', 'loader loader-sm'));
    append(mode, loading.message);

    const generation = state.generation;
    state.pending = true;
    renderControls();
    try {
        const data = await api('/api/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                message: text, book_type: mode, history: state.history,
            }),
        });
        loading.message.remove();
        // The document was replaced while this request ran, so neither the answer nor
        // its history entry belongs to the new document.
        if (generation !== state.generation) return;
        addMessage(mode, data.answer, { sources: data.sources });
        state.history.push(
            { role: 'user', content: text },
            { role: 'assistant', content: clip(data.answer) },
        );
        state.history.splice(0, state.history.length - MAX_HISTORY_MESSAGES);
    } catch (error) {
        loading.message.remove();
        if (generation !== state.generation) return; // A stale error is not news either.
        addMessage(mode, `❌ Error: ${describeError(error)}`);
    } finally {
        state.pending = false;
        renderControls();
    }
}

// ----- Upload --------------------------------------------------------------
async function uploadFile(file) {
    const mode = currentMode;
    const state = modes[mode];
    if (!file.name.toLowerCase().endsWith('.pdf')) {
        window.alert('Please choose a PDF file.');
        return;
    }
    if (file.size === 0) {
        window.alert('That file is empty.');
        return;
    }
    if (state.uploading) {
        window.alert('An upload for this mode is still processing.');
        return;
    }

    const form = new FormData();
    form.append('file', file);
    form.append('book_type', mode);
    state.uploading = true;
    renderControls();
    try {
        const data = await api('/api/upload', { method: 'POST', body: form });
        state.successMsg = data.message;
        // Always start a new generation, even with no history yet: a request that is
        // still in flight was asked about the previous document.
        const hadContext = state.history.length > 0 || state.pending;
        state.generation += 1;
        state.history = [];
        if (hadContext) {
            addMessage(mode, '_New document loaded. Earlier context was cleared._');
        }
    } catch (error) {
        // The server keeps the previous document, so its status stays visible.
        window.alert(`Upload failed (${mode}): ${describeError(error)}`);
    } finally {
        state.uploading = false;
        renderControls();
    }
}

// ----- Events --------------------------------------------------------------
document.querySelectorAll('.mode-btn').forEach((button) => {
    button.addEventListener('click', () => setMode(button.dataset.mode));
});
fileInput.addEventListener('change', () => {
    const [file] = fileInput.files;
    if (file) uploadFile(file);
    fileInput.value = ''; // Allows choosing the same file again.
});
dropZone.addEventListener('dragover', (event) => {
    event.preventDefault();
    dropZone.classList.add('dragover');
});
dropZone.addEventListener('dragleave', (event) => {
    event.preventDefault();
    dropZone.classList.remove('dragover');
});
dropZone.addEventListener('drop', (event) => {
    event.preventDefault();
    dropZone.classList.remove('dragover');
    const [file] = event.dataTransfer.files;
    if (file) uploadFile(file);
});
sendBtn.addEventListener('click', sendMessage);
chatInput.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        sendMessage();
    }
});

async function loadDocuments() {
    try {
        const documents = await api('/api/documents');
        for (const [mode, info] of Object.entries(documents)) {
            if (info && Object.hasOwn(modes, mode) && !modes[mode].successMsg) {
                modes[mode].successMsg = `Loaded: ${info.filename}`;
            }
        }
        renderControls();
    } catch {
        // Not fatal: uploading and chatting report their own errors.
    }
}
loadDocuments();
