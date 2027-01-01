let currentConversationId = null;
let isWorking = false;

// TTS state
let activeTTSSource = null;   // AbortController of the current TTS stream (null when idle)
let activeAudioCtx = null;    // Web AudioContext for the active playback session
let ttsNextStartTime = 0;     // scheduled start time for the next audio chunk

const messagesContainer = document.getElementById('messages');
const conversationList = document.getElementById('conversationList');
const conversationTitle = document.getElementById('activeConversationTitle');
const chatForm = document.getElementById('chatForm');
const messageInput = document.getElementById('messageInput');
const sendButton = document.getElementById('sendButton');
const voiceSelect = document.getElementById('voiceSelect');
const modelSelect = document.getElementById('modelSelect');
const effortSelect = document.getElementById('effortSelect');
const effortLabel = document.getElementById('effortLabel');
const openrouterPicker = document.getElementById('openrouterPicker');
const openrouterSearch = document.getElementById('openrouterSearch');
const openrouterModels = document.getElementById('openrouterModels');
const openrouterRemove = document.getElementById('openrouterRemove');
const inputHint = document.getElementById('inputHint');

const LOCAL_MODEL_ID = 'local';
const OPENROUTER_PREFIX = 'openrouter:';
const OPENROUTER_OTHER = '__openrouter_other__';
const CUSTOM_MODELS_KEY = 'localqwen-openrouter-custom';  // OpenRouter models added with "Other…"
const EFFORTS_KEY = 'localqwen-effort-by-model';          // last effort picked, per model
let modelInfo = { models: [], default_model: 'claude-sonnet-5-5', web_search: false };
let openrouterCatalogue = null;  // full OpenRouter model list, loaded on first "Other…"
let lastModelValue = null;

document.getElementById('newConversationButton').addEventListener('click', startNewConversation);

// ---------------------------------------------------------------------------
// Model and reasoning-effort pickers — populated from /models
// ---------------------------------------------------------------------------

function readStored(key, fallback) {
    try {
        const value = JSON.parse(localStorage.getItem(key));
        return value ?? fallback;
    } catch (_) {
        return fallback;
    }
}

function writeStored(key, value) {
    try {
        localStorage.setItem(key, JSON.stringify(value));
    } catch (_) {}
}

function customModels() {
    const saved = readStored(CUSTOM_MODELS_KEY, []);
    return Array.isArray(saved)
        ? saved.filter((m) => m && typeof m.id === 'string' && m.id.startsWith(OPENROUTER_PREFIX))
        : [];
}

// Server-listed models plus the OpenRouter models added in this browser (local last).
function allModels() {
    const listed = modelInfo.models || [];
    const extra = modelInfo.openrouter_configured
        ? customModels()
            .filter((m) => !listed.some((l) => l.id === m.id))
            .map((m) => ({ ...m, provider: 'openrouter', available: true, custom: true }))
        : [];
    return [
        ...listed.filter((m) => m.provider !== 'local'),
        ...extra,
        ...listed.filter((m) => m.provider === 'local'),
    ];
}

async function loadModels(keepSelection = null) {
    try {
        const response = await fetch('/models');
        modelInfo = await response.json();
    } catch (err) {
        console.warn('Could not load models:', err);
    }
    renderModelOptions();
    // Only cloud choices are restored after a reload, so the local model is never
    // loaded unless it is picked deliberately for a message.
    const savedModel = localStorage.getItem('localqwen-model');
    const restorable = allModels().some((m) => m.id === savedModel && m.provider !== 'local' && m.available);
    const keep = keepSelection && allModels().some((m) => m.id === keepSelection);
    modelSelect.value = keep ? keepSelection : (restorable ? savedModel : modelInfo.default_model);
    lastModelValue = modelSelect.value;
    updateModelControls();
}

function renderModelOptions() {
    modelSelect.replaceChildren();
    const models = allModels();
    const groups = [['anthropic', 'Cloud · Claude'], ['openrouter', 'Cloud · OpenRouter'], ['local', 'Local GPU']];
    for (const [provider, label] of groups) {
        const optgroup = document.createElement('optgroup');
        optgroup.label = label;
        models.filter((m) => m.provider === provider).forEach((m) => {
            const opt = document.createElement('option');
            opt.value = m.id;
            opt.textContent = m.label + (m.available ? '' : (m.provider === 'local' ? ' (needs setup)' : ' (needs API key)'));
            optgroup.appendChild(opt);
        });
        if (provider === 'openrouter' && modelInfo.openrouter_configured) {
            const other = document.createElement('option');
            other.value = OPENROUTER_OTHER;
            other.textContent = 'Other OpenRouter model…';
            optgroup.appendChild(other);
        }
        if (optgroup.children.length) modelSelect.appendChild(optgroup);
    }
}

function selectedModel() {
    return allModels().find((m) => m.id === modelSelect.value) || null;
}

// Each model has its own effort levels (Claude: low…max; OpenRouter: what the model supports).
function updateEffortOptions(model) {
    const levels = model?.efforts || [];
    effortSelect.replaceChildren();
    // Models with optional reasoning but no effort levels get an on/off switch.
    const isSwitch = levels.length === 2 && levels.includes('on');
    effortLabel.textContent = isSwitch ? 'Thinking' : 'Effort';
    levels.forEach((level) => {
        const opt = document.createElement('option');
        opt.value = level;
        const name = isSwitch ? (level === 'on' ? 'on' : 'off') : (level === 'none' ? 'none (no thinking)' : level);
        opt.textContent = level === model.default_effort ? `${name} (default)` : name;
        effortSelect.appendChild(opt);
    });
    let saved = readStored(EFFORTS_KEY, {})[model?.id];
    if (!saved && model?.provider === 'anthropic') saved = localStorage.getItem('localqwen-effort');
    effortSelect.value = levels.includes(saved) ? saved : (model?.default_effort || levels[0] || '');
    const show = levels.length > 0;
    effortSelect.disabled = !show;
    effortSelect.hidden = !show;
    effortLabel.hidden = !show;
}

function updateModelControls() {
    const model = selectedModel();
    const isLocal = modelSelect.value === LOCAL_MODEL_ID;
    updateEffortOptions(isLocal ? null : model);
    openrouterRemove.hidden = !model?.custom;
    if (model?.provider === 'local' && !isLocal) {
        messageInput.placeholder = `Ask ${model.label}`;
        inputHint.textContent = model.unavailable_reason
            || `${model.loaded ? 'Loaded.' : 'Loads on your first message to it and replaces any other loaded local model.'} `
                + 'Thinking: always on. No calculator, RAG or web search.';
        return;
    }
    if (isLocal) {
        messageInput.placeholder = 'Ask the local model; arithmetic problems use the calculator';
        inputHint.textContent = model?.loaded
            ? 'Local model loaded. Calculator results, RAG matches and candidate scores are saved with each turn. Web search is for cloud models only.'
            : 'The local model loads on your first message to it (GPU, can take a while). Web search is for cloud models only.';
        return;
    }
    messageInput.placeholder = `Ask ${model?.label || 'Claude'} anything`;
    if (model && !model.available) {
        inputHint.textContent = model.provider === 'openrouter'
            ? 'OpenRouter models need OPENROUTER_API_KEY in the .env file (then restart the server).'
            : 'Claude needs ANTHROPIC_API_KEY in the .env file (then restart the server).';
        return;
    }
    let search = modelInfo.web_search ? 'on (Tavily)' : 'off (add TAVILY_API_KEY to .env)';
    if (modelInfo.web_search && model?.tools === false) search = 'not supported by this model';
    const calculator = modelInfo.calculator && model?.tools !== false ? ' Calculator: on.' : '';
    const python = modelInfo.python && model?.tools !== false ? ' Python checks: on.' : '';
    const thinking = model?.provider === 'openrouter'
        ? 'Thinking is shown in collapsible blocks when the model shares it.'
        : 'Thinking is shown in collapsible blocks.';
    inputHint.textContent = `${thinking} Web search: ${search}.${calculator}${python}`;
}

function selectModel(id) {
    modelSelect.value = id;
    lastModelValue = modelSelect.value;
    if (modelSelect.value !== LOCAL_MODEL_ID) localStorage.setItem('localqwen-model', modelSelect.value);
    updateModelControls();
}

modelSelect.addEventListener('change', () => {
    if (modelSelect.value === OPENROUTER_OTHER) {
        openOpenRouterPicker();
        return;
    }
    closeOpenRouterPicker();
    selectModel(modelSelect.value);
});

effortSelect.addEventListener('change', () => {
    const efforts = readStored(EFFORTS_KEY, {});
    efforts[modelSelect.value] = effortSelect.value;
    writeStored(EFFORTS_KEY, efforts);
});

// "Other OpenRouter model…": search OpenRouter's catalogue and add a model to the picker.
function priceText(model) {
    const input = model.price_in_per_million;
    const output = model.price_out_per_million;
    if (input == null || output == null) return '';
    if (input === 0 && output === 0) return ' · free';
    return ` · $${input} in / $${output} out per M tokens`;
}

async function openOpenRouterPicker() {
    modelSelect.value = lastModelValue || modelInfo.default_model;  // keep a real model selected meanwhile
    openrouterPicker.hidden = false;
    openrouterSearch.value = '';
    openrouterSearch.focus();
    if (openrouterCatalogue) return;
    openrouterSearch.placeholder = 'Loading OpenRouter models…';
    try {
        const response = await fetch('/openrouter/models');
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || response.statusText);
        openrouterCatalogue = data.models || [];
        openrouterModels.replaceChildren(...openrouterCatalogue.map((m) => {
            const opt = document.createElement('option');
            opt.value = m.slug;
            opt.label = m.label + priceText(m);
            return opt;
        }));
        openrouterSearch.placeholder = `Search ${openrouterCatalogue.length} models, e.g. gemini`;
        // Refresh saved custom models (effort levels, tool support) from the new list.
        const fresh = customModels().map((m) => openrouterCatalogue.find((c) => c.id === m.id) || m);
        writeStored(CUSTOM_MODELS_KEY, fresh);
    } catch (err) {
        openrouterSearch.placeholder = 'Could not load the model list';
        inputHint.textContent = `OpenRouter model list: ${err.message}`;
    }
}

function closeOpenRouterPicker() {
    openrouterPicker.hidden = true;
}

function addOpenRouterModel() {
    const query = openrouterSearch.value.trim().toLowerCase();
    if (!query || !openrouterCatalogue) return;
    const found = openrouterCatalogue.find(
        (m) => m.slug.toLowerCase() === query || m.label.toLowerCase() === query
    );
    if (!found) {
        inputHint.textContent = `No OpenRouter model "${openrouterSearch.value.trim()}". Pick one from the suggestions.`;
        return;
    }
    if (!allModels().some((m) => m.id === found.id)) {
        writeStored(CUSTOM_MODELS_KEY, [...customModels(), found]);
    }
    closeOpenRouterPicker();
    renderModelOptions();
    selectModel(found.id);
}

document.getElementById('openrouterAdd').addEventListener('click', addOpenRouterModel);
document.getElementById('openrouterCancel').addEventListener('click', closeOpenRouterPicker);
openrouterSearch.addEventListener('keydown', (event) => {
    if (event.key === 'Enter') {
        event.preventDefault();
        addOpenRouterModel();
    } else if (event.key === 'Escape') {
        closeOpenRouterPicker();
    }
});
openrouterRemove.addEventListener('click', () => {
    const id = modelSelect.value;
    writeStored(CUSTOM_MODELS_KEY, customModels().filter((m) => m.id !== id));
    renderModelOptions();
    selectModel(modelInfo.default_model);
});

// ---------------------------------------------------------------------------
// Voice selector — populate from /tts/voices on startup
// ---------------------------------------------------------------------------

async function loadVoices() {
    try {
        const response = await fetch('/tts/voices');
        const data = await response.json();
        const voices = data.voices || [];
        const savedVoice = localStorage.getItem('localqwen-tts-voice') || 'af_heart';
        voiceSelect.replaceChildren();

        // Group by accent
        const groups = { US: [], UK: [] };
        voices.forEach((v) => { (groups[v.accent] || []).push(v); });

        for (const [accent, label] of [['US', 'American English'], ['UK', 'British English']]) {
            if (!groups[accent].length) continue;
            const optgroup = document.createElement('optgroup');
            optgroup.label = label;
            groups[accent].forEach((v) => {
                const opt = document.createElement('option');
                opt.value = v.id;
                opt.textContent = `${v.name} (${v.gender})`;
                opt.selected = v.id === savedVoice;
                optgroup.appendChild(opt);
            });
            voiceSelect.appendChild(optgroup);
        }
    } catch (err) {
        console.warn('Could not load TTS voices:', err);
        voiceSelect.innerHTML = '<option value="af_heart">Heart (F) – default</option>';
    }
}

voiceSelect.addEventListener('change', () => {
    localStorage.setItem('localqwen-tts-voice', voiceSelect.value);
    stopTTS(); // cancel any in-progress playback when voice changes
});

chatForm.addEventListener('submit', async (event) => {
    event.preventDefault();
    const question = messageInput.value.trim();
    if (!question || isWorking) return;

    addUserMessage(question);
    messageInput.value = '';
    const assistantId = `assistant-${Date.now()}`;
    renderAssistantShell(assistantId);
    const model = modelSelect.value || modelInfo.default_model;
    addLoadingIndicator(
        assistantId,
        model === LOCAL_MODEL_ID ? 'Waiting for the local model…' : `Waiting for ${selectedModel()?.label || 'Claude'}…`
    );

    isWorking = true;
    sendButton.disabled = true;
    messageInput.disabled = true;
    try {
        await sendMessage(question, assistantId);
    } catch (error) {
        console.error('Chat error:', error);
        updateAssistantText(assistantId, `Error: ${error.message}`);
        removeLoadingIndicator(assistantId);
    } finally {
        isWorking = false;
        sendButton.disabled = false;
        messageInput.disabled = false;
        messageInput.focus();
    }
});

async function initializeHistory() {
    try {
        const response = await fetch('/conversations');
        const data = await response.json();
        const items = data.conversations || [];
        renderConversationList(items);

        const savedId = localStorage.getItem('localqwen-current-conversation');
        const selected = items.find((item) => item.id === savedId) || items[0];
        if (selected) await openConversation(selected.id);
    } catch (error) {
        console.error('Could not load conversation history:', error);
    }
}

async function sendMessage(question, assistantId) {
    const model = modelSelect.value || modelInfo.default_model;
    const controller = new AbortController();
    // Generous: high-effort cloud turns with searches, or the first local-model load, take time.
    const timeoutId = setTimeout(() => controller.abort(), 20 * 60 * 1000);
    const live = { text: '', thinkBody: null, thinkSummary: null, searchCards: [], pythonCards: [], renderQueued: false };

    const queueTextRender = () => {
        if (live.renderQueued) return;
        live.renderQueued = true;
        requestAnimationFrame(() => {
            live.renderQueued = false;
            updateAssistantText(assistantId, live.text);
        });
    };

    try {
        const response = await fetch('/chat/stream', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                message: question,
                conversation_id: currentConversationId,
                model,
                effort: model === LOCAL_MODEL_ID || effortSelect.hidden ? null : (effortSelect.value || null),
            }),
            signal: controller.signal
        });
        if (!response.ok || !response.body) {
            let detail = response.statusText;
            try {
                const errData = await response.json();
                if (errData.detail) detail = errData.detail;
            } catch (_) {}
            throw new Error(`HTTP ${response.status}: ${detail}`);
        }

        let finalData = null;
        await readSSE(response, (eventName, data) => {
            switch (eventName) {
                case 'conversation':
                    currentConversationId = data.conversation_id;
                    localStorage.setItem('localqwen-current-conversation', currentConversationId);
                    break;
                case 'status':
                    setLoadingText(assistantId, data.text);
                    break;
                case 'thinking_start': {
                    removeLoadingIndicator(assistantId);
                    const block = renderThinkBlock(assistantId, '', null, true);
                    live.thinkBody = block.body;
                    live.thinkSummary = block.summary;
                    break;
                }
                case 'thinking':
                    if (live.thinkBody) {
                        live.thinkBody.textContent += data.text;
                        scrollToBottom();
                    }
                    break;
                case 'thinking_end':
                    if (live.thinkSummary) {
                        live.thinkSummary.textContent = thinkLabel(data.seconds);
                        live.thinkSummary.parentElement.open = false;
                    }
                    live.thinkBody = null;
                    live.thinkSummary = null;
                    break;
                case 'text':
                    removeLoadingIndicator(assistantId);
                    live.text += data.text;
                    queueTextRender();
                    break;
                case 'tool_call':
                    removeLoadingIndicator(assistantId);
                    if (data.tool === 'web_search') {
                        live.searchCards.push(renderSearchCard(assistantId, { query: data.query, pending: true }));
                    } else if (data.tool === 'run_python') {
                        live.pythonCards.push(renderPythonCard(assistantId, data, true));
                    }
                    break;
                case 'tool_result':
                    if (data.tool === 'web_search') {
                        const card = live.searchCards.shift();
                        if (card) fillSearchCard(card, data);
                    } else if (data.tool === 'run_python') {
                        const card = live.pythonCards.shift();
                        if (card) fillPythonCard(card, data);
                        else renderPythonCard(assistantId, data);
                    } else {
                        renderToolCallCard(assistantId, 0, data);
                    }
                    break;
                case 'fallback':
                case 'notice':
                    renderNotice(assistantId, eventName === 'fallback'
                        ? `Switched from ${data.from || 'the requested model'} to ${data.to || 'a fallback model'} after a safety decline.`
                        : data.text);
                    break;
                case 'error':
                    throw new Error(data.detail || 'Generation failed');
                case 'done':
                    finalData = data;
                    break;
                default:
                    break;
            }
        });
        if (!finalData) throw new Error('The connection closed before the answer finished.');

        // Re-render from the saved form so a live view and a reopened chat look the same.
        renderAssistantMessage(assistantId, finalData.response || '', finalData.metadata || {});
        const cleanTitle = question.replace(/\s+/g, ' ').trim();
        conversationTitle.textContent = cleanTitle ? (cleanTitle.slice(0, 58) + (cleanTitle.length > 58 ? '…' : '')) : 'New chat';
        // Refresh the "loaded" hint; keep the picker on the model the user has selected.
        if ((modelInfo.models || []).some((m) => m.id === model && m.provider === 'local')) {
            loadModels(modelSelect.value).catch(() => {});
        }
        await refreshConversationList();
    } catch (error) {
        if (error.name === 'AbortError') throw new Error('Request timed out after 20 minutes');
        throw error;
    } finally {
        clearTimeout(timeoutId);
    }
}

/** Read a text/event-stream response body, calling onEvent(name, parsedJson) per event. */
async function readSSE(response, onEvent) {
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let boundary;
        while ((boundary = buffer.indexOf('\n\n')) !== -1) {
            const rawEvent = buffer.slice(0, boundary);
            buffer = buffer.slice(boundary + 2);
            let eventName = 'message';
            const dataLines = [];
            for (const line of rawEvent.split('\n')) {
                if (line.startsWith('event:')) eventName = line.slice(6).trim();
                else if (line.startsWith('data:')) dataLines.push(line.slice(5).replace(/^ /, ''));
            }
            let data = {};
            try { data = JSON.parse(dataLines.join('\n') || '{}'); } catch (_) {}
            onEvent(eventName, data);
        }
    }
}

async function refreshConversationList() {
    const response = await fetch('/conversations');
    const data = await response.json();
    renderConversationList(data.conversations || []);
}

function renderConversationList(conversations) {
    conversationList.replaceChildren();
    if (!conversations.length) {
        const empty = document.createElement('p');
        empty.className = 'history-empty';
        empty.textContent = 'Your chats will appear here.';
        conversationList.appendChild(empty);
        return;
    }

    conversations.forEach((conversation) => {
        const row = document.createElement('div');
        row.className = 'conversation-row';
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'conversation-item';
        if (conversation.id === currentConversationId) button.classList.add('active');
        const title = document.createElement('span');
        title.className = 'conversation-item-title';
        title.textContent = conversation.title || 'New chat';
        const detail = document.createElement('span');
        detail.className = 'conversation-item-detail';
        detail.textContent = `${formatDate(conversation.updated_at)} · ${Math.ceil(conversation.message_count / 2)} turns`;
        button.append(title, detail);
        button.addEventListener('click', () => openConversation(conversation.id));

        const deleteButton = document.createElement('button');
        deleteButton.type = 'button';
        deleteButton.className = 'conversation-delete';
        deleteButton.textContent = '×';
        deleteButton.setAttribute('aria-label', `Delete conversation: ${conversation.title || 'New chat'}`);
        deleteButton.title = 'Delete conversation';
        deleteButton.disabled = isWorking;
        deleteButton.addEventListener('click', () => deleteConversation(conversation));

        row.append(button, deleteButton);
        conversationList.appendChild(row);
    });
}

async function deleteConversation(conversation) {
    if (isWorking || !window.confirm(`Delete “${conversation.title || 'New chat'}”? This cannot be undone.`)) return;
    try {
        const response = await fetch(`/conversations/${encodeURIComponent(conversation.id)}`, { method: 'DELETE' });
        if (!response.ok) throw new Error(`Conversation could not be deleted (HTTP ${response.status})`);
        if (currentConversationId === conversation.id) startNewConversation();
        await refreshConversationList();
    } catch (error) {
        console.error('Could not delete conversation:', error);
        window.alert(error.message);
    }
}

async function openConversation(conversationId) {
    if (isWorking) return;
    try {
        const response = await fetch(`/conversations/${encodeURIComponent(conversationId)}`);
        if (!response.ok) throw new Error('Conversation could not be loaded');
        const conversation = await response.json();
        currentConversationId = conversation.id;
        localStorage.setItem('localqwen-current-conversation', currentConversationId);
        conversationTitle.textContent = conversation.title || 'New chat';
        messagesContainer.replaceChildren();

        for (const message of conversation.messages || []) {
            if (message.role === 'user') {
                addUserMessage(message.content, false);
            } else if (message.role === 'assistant') {
                const assistantId = message.id || `assistant-${Date.now()}-${Math.random()}`;
                renderAssistantShell(assistantId);
                renderAssistantMessage(assistantId, message.content || '', message.metadata || {}, false);
            }
        }
        await refreshConversationList();
        scrollToBottom();
    } catch (error) {
        console.error('Could not open conversation:', error);
    }
}

function startNewConversation() {
    if (isWorking) return;
    currentConversationId = null;
    localStorage.removeItem('localqwen-current-conversation');
    conversationTitle.textContent = 'New chat';
    messagesContainer.replaceChildren();
    renderConversationListFromCurrent();
    messageInput.focus();
}

async function renderConversationListFromCurrent() {
    try {
        await refreshConversationList();
    } catch (error) {
        console.error('Could not refresh conversation history:', error);
    }
}

function addUserMessage(content, scroll = true) {
    const wrapper = document.createElement('div');
    wrapper.className = 'message user';
    const avatar = document.createElement('div');
    avatar.className = 'message-avatar';
    avatar.textContent = '👤';
    const text = document.createElement('div');
    text.className = 'message-content user-message-text';
    text.textContent = content;
    wrapper.append(avatar, text);
    messagesContainer.appendChild(wrapper);
    if (scroll) scrollToBottom();
}

function renderAssistantShell(assistantId) {
    const wrapper = document.createElement('div');
    wrapper.className = 'message assistant';
    wrapper.id = `message-${assistantId}`;
    const avatar = document.createElement('div');
    avatar.className = 'message-avatar';
    avatar.textContent = '🤖';
    const content = document.createElement('div');
    content.className = 'message-content';
    content.id = `message-content-${assistantId}`;
    wrapper.append(avatar, content);
    messagesContainer.appendChild(wrapper);
}

// ---------------------------------------------------------------------------
// TTS — streaming playback via Web Audio API + SSE
// ---------------------------------------------------------------------------

function stopTTS() {
    if (activeTTSSource) {
        activeTTSSource.abort();
        activeTTSSource = null;
    }
    if (activeAudioCtx) {
        activeAudioCtx.close().catch(() => {});
        activeAudioCtx = null;
    }
    ttsNextStartTime = 0;
    // Reset all speaker buttons to idle state
    document.querySelectorAll('.tts-btn.playing').forEach((btn) => {
        btn.textContent = '🔊';
        btn.classList.remove('playing');
        btn.title = 'Read aloud';
    });
}

/**
 * Inject a speaker button into the message content area.
 * getText: function that returns the plain-text content to synthesise.
 */
function attachSpeakerButton(assistantId, getText) {
    const content = document.getElementById(`message-content-${assistantId}`);
    if (!content) return;

    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'tts-btn';
    btn.textContent = '🔊';
    btn.title = 'Read aloud';

    btn.addEventListener('click', async () => {
        // Toggle off if already playing.
        if (btn.classList.contains('playing')) {
            stopTTS();
            return;
        }
        // Stop any other ongoing playback first.
        stopTTS();

        const text = typeof getText === 'function' ? getText() : getText;
        if (!text || !text.trim()) return;

        const voice = voiceSelect.value || 'af_heart';

        btn.textContent = '⏳';
        btn.classList.add('playing');
        btn.title = 'Stop';

        try {
            const ctx = new AudioContext();
            activeAudioCtx = ctx;
            ttsNextStartTime = ctx.currentTime;

            // POST keeps long answers out of the URL (EventSource only supports GET),
            // so the SSE stream is read manually from the fetch response body.
            const abortController = new AbortController();
            activeTTSSource = abortController;
            let firstChunk = true;

            const playChunk = async (data) => {
                if (!data) return;
                try {
                    // Decode base64 WAV blob sent per sentence chunk.
                    const binary = atob(data);
                    const bytes = new Uint8Array(binary.length);
                    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);

                    const audioBuffer = await ctx.decodeAudioData(bytes.buffer.slice(0));

                    if (firstChunk) {
                        btn.textContent = '⏹';
                        firstChunk = false;
                    }

                    const source = ctx.createBufferSource();
                    source.buffer = audioBuffer;
                    source.connect(ctx.destination);

                    // Schedule chunk immediately after the previous one ends.
                    const startAt = Math.max(ttsNextStartTime, ctx.currentTime + 0.01);
                    source.start(startAt);
                    ttsNextStartTime = startAt + audioBuffer.duration;
                } catch (decodeErr) {
                    console.warn('[TTS] Chunk decode error:', decodeErr);
                }
            };

            const response = await fetch('/tts/stream', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text, voice }),
                signal: abortController.signal,
            });
            if (!response.ok || !response.body) throw new Error(`HTTP ${response.status}`);

            // Parse SSE events ("event: x\ndata: y\n\n"). Chunks are decoded one at a
            // time so they are always scheduled in order.
            const reader = response.body.getReader();
            const decoder = new TextDecoder();
            let buffer = '';
            let finished = false;
            while (!finished) {
                const { value, done } = await reader.read();
                if (done) break;
                buffer += decoder.decode(value, { stream: true });
                let boundary;
                while ((boundary = buffer.indexOf('\n\n')) !== -1) {
                    const rawEvent = buffer.slice(0, boundary);
                    buffer = buffer.slice(boundary + 2);
                    let eventName = 'message';
                    const dataLines = [];
                    for (const line of rawEvent.split('\n')) {
                        if (line.startsWith('event:')) eventName = line.slice(6).trim();
                        else if (line.startsWith('data:')) dataLines.push(line.slice(5).trim());
                    }
                    const data = dataLines.join('\n');
                    if (eventName === 'message') await playChunk(data);
                    else if (eventName === 'error') console.warn('[TTS] Server error:', data);
                    else if (eventName === 'done') finished = true;
                }
            }

            if (activeTTSSource !== abortController) return; // stopped or replaced meanwhile
            activeTTSSource = null;
            // Reset button after the last chunk finishes playing.
            const delay = Math.max(0, (ttsNextStartTime - ctx.currentTime) * 1000 + 200);
            setTimeout(() => {
                btn.textContent = '🔊';
                btn.classList.remove('playing');
                btn.title = 'Read aloud';
            }, delay);
        } catch (err) {
            if (err.name !== 'AbortError') {
                console.error('[TTS] Playback error:', err);
                stopTTS();
            }
        }
    });

    content.appendChild(btn);
}

/**
 * Render one saved assistant message: <think> blocks become collapsible
 * "Thought for …" sections, then tool cards, the answer, and turn details.
 */
function renderAssistantMessage(assistantId, value, metadata, scroll = true) {
    const content = document.getElementById(`message-content-${assistantId}`);
    if (!content) return;
    content.replaceChildren();
    if (metadata.rag_matches?.length) renderRAGCard(assistantId, metadata.rag_matches);

    const { thoughts, answer } = splitThinking(value);
    const calls = metadata.tool_calls || [];
    const seconds = metadata.thinking_seconds || [];
    // The timeline keeps thinking and searches in the order they happened.
    const timeline = Array.isArray(metadata.timeline) && metadata.timeline.length
        ? metadata.timeline
        : [...thoughts.map(() => 'think'), ...calls.map(() => 'tool')];
    let thoughtIndex = 0;
    let callIndex = 0;
    const renderThought = () => { renderThinkBlock(assistantId, thoughts[thoughtIndex], seconds[thoughtIndex]); thoughtIndex += 1; };
    const renderCall = () => { renderToolCall(assistantId, callIndex, calls[callIndex]); callIndex += 1; };
    for (const entry of timeline) {
        if (entry === 'think' && thoughtIndex < thoughts.length) renderThought();
        else if (entry === 'tool' && callIndex < calls.length) renderCall();
    }
    while (thoughtIndex < thoughts.length) renderThought();
    while (callIndex < calls.length) renderCall();
    (metadata.fallbacks || []).forEach((f) => {
        renderNotice(assistantId, `Switched from ${f.from || 'the requested model'} to ${f.to || 'a fallback model'} after a safety decline.`);
    });

    updateAssistantText(assistantId, answer, scroll);
    renderMetadataCard(assistantId, metadata);
    attachSpeakerButton(assistantId, () => {
        return document.getElementById(`answer-${assistantId}`)?.innerText || answer;
    });
}

/** Split "<think>…</think> answer" text into thought strings and the visible answer. */
function splitThinking(value) {
    const thoughts = [];
    let answer = (value || '').replace(/<think\b[^>]*>([\s\S]*?)<\/think\s*>/gi, (_, thought) => {
        if (thought.trim()) thoughts.push(thought.trim());
        return '';
    });
    const unclosed = answer.match(/<think\b[^>]*>([\s\S]*)$/i);
    if (unclosed) {
        if (unclosed[1].trim()) thoughts.push(unclosed[1].trim());
        answer = answer.slice(0, unclosed.index);
    }
    return { thoughts, answer: answer.replace(/<\/?think\s*>/gi, '').trim() };
}

function thinkLabel(seconds) {
    if (!Number.isFinite(seconds) || seconds <= 0) return '💭 Thoughts';
    if (seconds < 60) return `💭 Thought for ${seconds.toFixed(1)} s`;
    return `💭 Thought for ${Math.floor(seconds / 60)} min ${Math.round(seconds % 60)} s`;
}

/** Insert a process element (thought, search, notice) above the answer text. */
function insertBeforeAnswer(assistantId, element) {
    const content = document.getElementById(`message-content-${assistantId}`);
    if (!content) return;
    const anchor = document.getElementById(`answer-${assistantId}`) || document.getElementById(`loading-${assistantId}`);
    if (anchor && anchor.parentElement === content) content.insertBefore(element, anchor);
    else content.appendChild(element);
}

function renderThinkBlock(assistantId, text, seconds, live = false) {
    const details = document.createElement('details');
    details.className = 'think-block';
    details.open = live;
    const summary = document.createElement('summary');
    summary.textContent = live ? '💭 Thinking…' : thinkLabel(seconds);
    const body = document.createElement('div');
    body.className = live ? 'think-content live' : 'think-content';
    if (text) renderMarkdownInto(body, text);
    details.append(summary, body);
    insertBeforeAnswer(assistantId, details);
    return { details, summary, body };
}

function renderToolCall(assistantId, index, toolCall) {
    if (toolCall.tool === 'web_search') {
        fillSearchCard(renderSearchCard(assistantId, toolCall), toolCall);
    } else if (toolCall.tool === 'run_python') {
        renderPythonCard(assistantId, toolCall);
    } else {
        renderToolCallCard(assistantId, index, toolCall);
    }
}

// Sandboxed Python verification scripts (run_python): code, output, error, resources.
function renderPythonCard(assistantId, call, pending = false) {
    const card = document.createElement('details');
    card.className = 'tool-card python-card';
    card.appendChild(document.createElement('summary'));
    insertBeforeAnswer(assistantId, card);
    fillPythonCard(card, call, pending);
    return card;
}

function fillPythonCard(card, call, pending = false) {
    const purpose = call.purpose || 'Python check';
    let status = '';
    if (!pending) {
        if (call.success) status = ` · ✓ ${((call.elapsed_ms || 0) / 1000).toFixed(1)} s`;
        else status = call.limit_hit ? ` · ✗ ${call.limit_hit} limit` : ' · ✗ error';
    }
    card.querySelector('summary').textContent = pending
        ? `🐍 Running a Python check: ${purpose}…`
        : `🐍 Python check: ${purpose}${status}`;
    card.querySelectorAll('.python-section').forEach((el) => el.remove());
    addPythonSection(card, 'Code', call.code || '', 'python-code');
    if (pending) return;
    if (call.stdout) addPythonSection(card, call.truncated ? 'Output (truncated)' : 'Output', call.stdout, 'python-output');
    if (call.error) addPythonSection(card, 'Error', call.error, 'python-error');
    const stats = [];
    if (call.cpu_seconds != null) stats.push(`CPU ${call.cpu_seconds} s`);
    if (call.peak_memory_mb != null) stats.push(`peak memory ${call.peak_memory_mb} MB`);
    if (call.elapsed_ms != null) stats.push(`wall ${(call.elapsed_ms / 1000).toFixed(2)} s`);
    if (stats.length) {
        const line = document.createElement('div');
        line.className = 'python-section python-stats';
        line.textContent = stats.join(' · ');
        card.appendChild(line);
    }
}

function addPythonSection(card, label, text, className) {
    const wrap = document.createElement('div');
    wrap.className = 'python-section';
    const title = document.createElement('div');
    title.className = 'python-label';
    title.textContent = label;
    const pre = document.createElement('pre');
    pre.className = className;
    pre.textContent = text;
    wrap.append(title, pre);
    card.appendChild(wrap);
}

function renderSearchCard(assistantId, call) {
    const card = document.createElement('details');
    card.className = 'tool-card search-card';
    const summary = document.createElement('summary');
    summary.textContent = `🔎 Searching the web: “${call.query || ''}”…`;
    card.appendChild(summary);
    insertBeforeAnswer(assistantId, card);
    return card;
}

function fillSearchCard(card, call) {
    const summary = card.querySelector('summary');
    const results = call.results || [];
    summary.textContent = call.success === false
        ? `🔎 Web search failed: “${call.query || ''}”`
        : `🔎 Web search · “${call.query || ''}” · ${results.length} result${results.length === 1 ? '' : 's'} · ${call.elapsed_ms ?? 0} ms`;
    card.querySelectorAll('.search-results, .metadata-line').forEach((el) => el.remove());
    if (call.success === false) {
        appendMetadataLine(card, 'Error', call.error || 'unknown error');
        return;
    }
    const list = document.createElement('ol');
    list.className = 'search-results';
    results.forEach((result) => {
        const item = document.createElement('li');
        let safeUrl = null;
        try {
            const parsed = new URL(result.url);
            if (parsed.protocol === 'http:' || parsed.protocol === 'https:') safeUrl = parsed.href;
        } catch (_) {}
        if (safeUrl) {
            const link = document.createElement('a');
            link.href = safeUrl;
            link.target = '_blank';
            link.rel = 'noopener noreferrer';
            link.textContent = result.title || safeUrl;
            const host = document.createElement('span');
            host.className = 'search-host';
            host.textContent = ` · ${new URL(safeUrl).hostname}`;
            item.append(link, host);
        } else {
            item.textContent = result.title || result.url || '';
        }
        list.appendChild(item);
    });
    card.appendChild(list);
}

function renderNotice(assistantId, text) {
    if (!text) return;
    const notice = document.createElement('div');
    notice.className = 'turn-notice';
    notice.textContent = text;
    insertBeforeAnswer(assistantId, notice);
}

function updateAssistantText(assistantId, value, scroll = true) {
    const content = document.getElementById(`message-content-${assistantId}`);
    if (!content) return;
    let answer = document.getElementById(`answer-${assistantId}`);
    if (!answer) {
        answer = document.createElement('div');
        answer.className = 'assistant-text';
        answer.id = `answer-${assistantId}`;
        content.appendChild(answer);
    }
    renderMarkdownInto(answer, value);
    if (scroll) scrollToBottom();
}

/** Markdown + KaTeX rendering, sanitised with DOMPurify. */
function renderMarkdownInto(element, value) {
    if (window.marked && window.DOMPurify) {
        try {
            const protectedMath = protectLatexDelimiters(value);
            const parseFn = typeof window.marked.parse === 'function' ? window.marked.parse.bind(window.marked) : window.marked;
            const markdown = parseFn(protectedMath.text, { gfm: true, breaks: true });
            element.innerHTML = window.DOMPurify.sanitize(markdown, { USE_PROFILES: { html: true } });
            if (window.renderMathInElement) {
                restoreLatexDelimiters(element, protectedMath.expressions);
                addInlineMathDelimiters(element);
                window.renderMathInElement(element, {
                    delimiters: [
                        { left: '$$', right: '$$', display: true },
                        { left: '\\[', right: '\\]', display: true },
                        { left: '\\(', right: '\\)', display: false },
                        { left: '$', right: '$', display: false }
                    ],
                    throwOnError: false
                });
            }
        } catch (renderError) {
            console.warn('Rich text rendering failed, falling back to plain text:', renderError);
            element.textContent = value;
        }
    } else {
        element.textContent = value;
    }
}

function protectLatexDelimiters(value) {
    const expressions = [];
    const delimiters = /\\\[([\s\S]*?)\\\]|\\\(([\s\S]*?)\\\)|\$\$([\s\S]*?)\$\$|\$([^\n$]+?)\$/g;
    const text = value.replace(delimiters, (expression, displayBracket, inlineParen, displayDollar, inlineDollar) => {
        const index = expressions.push(expression) - 1;
        return `LATEXPLACEHOLDER${index}TOKEN`;
    });
    return { text, expressions };
}

function restoreLatexDelimiters(root, expressions) {
    if (!expressions.length) return;
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    const textNodes = [];
    while (walker.nextNode()) textNodes.push(walker.currentNode);
    const placeholderPattern = /LATEXPLACEHOLDER(\d+)TOKEN/g;
    for (const node of textNodes) {
        const text = node.nodeValue;
        const chunks = [];
        let cursor = 0;
        let match;
        while ((match = placeholderPattern.exec(text)) !== null) {
            chunks.push(document.createTextNode(text.slice(cursor, match.index)));
            chunks.push(document.createTextNode(expressions[Number(match[1])] || match[0]));
            cursor = match.index + match[0].length;
        }
        if (cursor > 0) {
            chunks.push(document.createTextNode(text.slice(cursor)));
            const fragment = document.createDocumentFragment();
            chunks.forEach((chunk) => fragment.appendChild(chunk));
            node.replaceWith(fragment);
        }
        placeholderPattern.lastIndex = 0;
    }
}

function addInlineMathDelimiters(root) {
    const groupedCommands = new Map([
        ['frac', 2], ['dfrac', 2], ['tfrac', 2], ['sqrt', 1],
        ['text', 1], ['mathrm', 1], ['mathbf', 1], ['mathit', 1],
        ['overline', 1], ['underline', 1]
    ]);
    const mathCommands = new Set([
        ...groupedCommands.keys(), 'pi', 'theta', 'alpha', 'beta', 'gamma', 'delta',
        'lambda', 'mu', 'sigma', 'omega', 'pm', 'mp', 'times', 'cdot', 'div',
        'neq', 'leq', 'geq', 'approx', 'partial', 'infty', 'sum', 'prod', 'int',
        'log', 'ln', 'sin', 'cos', 'tan', 'exp', 'lim', 'to'
    ]);
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    const textNodes = [];
    while (walker.nextNode()) textNodes.push(walker.currentNode);

    for (const node of textNodes) {
        if (node.parentElement?.closest('code, pre, .katex') || /\$|\\\(|\\\[/.test(node.nodeValue)) continue;
        const text = node.nodeValue;
        const commandPattern = /\\([a-zA-Z]+)/g;
        const chunks = [];
        let cursor = 0;
        let match;
        while ((match = commandPattern.exec(text)) !== null) {
            const command = match[1];
            if (!mathCommands.has(command)) continue;
            let end = match.index + match[0].length;
            const argumentCount = groupedCommands.get(command) || 0;
            let valid = true;
            for (let argument = 0; argument < argumentCount; argument += 1) {
                while (/\s/.test(text[end] || '') && end < text.length) end += 1;
                if (command === 'sqrt' && argument === 0 && text[end] === '[') {
                    const optionalEnd = text.indexOf(']', end + 1);
                    if (optionalEnd >= 0) end = optionalEnd + 1;
                    while (/\s/.test(text[end] || '') && end < text.length) end += 1;
                }
                if (text[end] !== '{') {
                    valid = false;
                    break;
                }
                let depth = 0;
                let groupEnd = end;
                for (; groupEnd < text.length; groupEnd += 1) {
                    if (text[groupEnd] === '{' && text[groupEnd - 1] !== '\\') depth += 1;
                    if (text[groupEnd] === '}' && text[groupEnd - 1] !== '\\') depth -= 1;
                    if (depth === 0) break;
                }
                if (depth !== 0) {
                    valid = false;
                    break;
                }
                end = groupEnd + 1;
            }
            if (!valid || match.index < cursor) continue;
            chunks.push(document.createTextNode(text.slice(cursor, match.index)));
            chunks.push(document.createTextNode(`\\(${text.slice(match.index, end)}\\)`));
            cursor = end;
            commandPattern.lastIndex = end;
        }
        if (cursor > 0) {
            chunks.push(document.createTextNode(text.slice(cursor)));
            const fragment = document.createDocumentFragment();
            chunks.forEach((chunk) => fragment.appendChild(chunk));
            node.replaceWith(fragment);
        }
    }
}

function renderRAGCard(assistantId, matches) {
    const content = document.getElementById(`message-content-${assistantId}`);
    if (!content || !matches || !matches.length) return;
    const card = document.createElement('details');
    card.className = 'rag-card';
    const summary = document.createElement('summary');
    summary.textContent = `📚 Wikipedia QA Reference · ${matches.length} match${matches.length > 1 ? 'es' : ''}`;
    card.appendChild(summary);

    matches.forEach((match, idx) => {
        const item = document.createElement('div');
        item.className = 'rag-item';

        const q = document.createElement('div');
        q.className = 'rag-q';
        q.textContent = `Q: ${match.question || ''}`;

        const a = document.createElement('div');
        a.className = 'rag-a';
        a.textContent = `A: ${match.answer || ''}`;

        const score = document.createElement('div');
        score.className = 'rag-score';
        score.textContent = `Distance: ${match.distance ?? 'n/a'} · Similarity: ${match.similarity ?? 'n/a'}`;

        item.append(q, a, score);
        card.appendChild(item);
    });
    content.appendChild(card);
}

function renderToolCallCard(assistantId, index, toolCall) {
    const content = document.getElementById(`message-content-${assistantId}`);
    if (!content) return;
    const card = document.createElement('details');
    card.className = 'tool-card';
    const summary = document.createElement('summary');
    summary.textContent = `🧮 Calculator · ${toolCall.success === false ? 'error' : `${toolCall.elapsed_ms ?? 0} ms`}`;
    card.appendChild(summary);
    appendMetadataLine(card, 'Expression', toolCall.expression || '');
    appendMetadataLine(card, toolCall.success === false ? 'Error' : 'Result', toolCall.error || toolCall.result || '');
    insertBeforeAnswer(assistantId, card);
}

function renderMetadataCard(assistantId, metadata) {
    const content = document.getElementById(`message-content-${assistantId}`);
    if (!content || !metadata.timestamp_utc) return;
    const details = document.createElement('details');
    details.className = 'turn-metadata';
    const summary = document.createElement('summary');
    summary.textContent = 'Turn details';
    details.appendChild(summary);

    appendMetadataLine(details, 'Timestamp', formatDate(metadata.timestamp_utc, true));
    appendMetadataLine(details, 'Duration', `${metadata.duration_seconds ?? 0} s`);
    appendMetadataLine(details, 'Model', metadata.model_name || '');
    if (metadata.provider === 'anthropic' || metadata.provider === 'openrouter') {
        const openrouter = metadata.provider === 'openrouter';
        if (openrouter) {
            appendMetadataLine(details, 'Provider', 'OpenRouter');
            if (metadata.served_by && metadata.served_by !== metadata.requested_model) {
                appendMetadataLine(details, 'Served by', metadata.served_by);
            }
        } else if (metadata.served_by && metadata.served_by !== metadata.model_id) {
            appendMetadataLine(details, 'Requested model', metadata.model_id);
        }
        appendMetadataLine(details, 'Reasoning effort', metadata.effort || (openrouter ? 'model default' : ''));
        const searches = (metadata.tool_calls || []).filter((call) => call.tool === 'web_search').length;
        let search = metadata.web_search_enabled ? `${searches} search${searches === 1 ? '' : 'es'}` : 'Off (no TAVILY_API_KEY)';
        if (metadata.web_search_supported === false) search = 'Not supported by this model';
        appendMetadataLine(details, 'Web search', search);
        if (metadata.calculator_enabled !== undefined) {
            const calcs = (metadata.tool_calls || []).filter((call) => call.tool === 'calculator').length;
            appendMetadataLine(
                details,
                'Calculator',
                metadata.calculator_enabled ? `${calcs} call${calcs === 1 ? '' : 's'}` : 'Not available for this model'
            );
        }
        if (metadata.python_enabled !== undefined) {
            const runs = (metadata.tool_calls || []).filter((call) => call.tool === 'run_python').length;
            appendMetadataLine(
                details,
                'Python checks',
                metadata.python_enabled ? `${runs} run${runs === 1 ? '' : 's'}` : 'Not available for this model'
            );
        }
        const usage = metadata.usage || {};
        const cached = usage.cache_read_input_tokens ? `; ${usage.cache_read_input_tokens} cached` : '';
        const reasoning = usage.reasoning_tokens ? ` (${usage.reasoning_tokens} reasoning)` : '';
        appendMetadataLine(details, 'Tokens', `${usage.input_tokens ?? 0} in${cached} / ${usage.output_tokens ?? 0} out${reasoning}`);
        if (typeof usage.cost === 'number') {
            appendMetadataLine(details, 'Cost', `$${usage.cost.toFixed(4)} (OpenRouter credits)`);
        }
        appendMetadataLine(details, 'Stop reason', metadata.stop_reason || '');
        if (metadata.refusal) {
            appendMetadataLine(details, 'Refusal', metadata.refusal.category || 'no category given');
        }
        content.appendChild(details);
        return;
    }
    if (metadata.runtime === 'llama.cpp') {
        appendMetadataLine(details, 'Runtime', `llama.cpp · ${metadata.gguf_file}`);
        appendMetadataLine(details, 'Tokens out', `about ${metadata.generated_tokens}`);
        appendMetadataLine(details, 'Context / new token limit', `${metadata.max_length} / ${metadata.max_new_tokens}`);
        appendMetadataLine(details, 'Sampling', `temp ${metadata.generation.temperature}; top-p ${metadata.generation.top_p}`);
        appendMetadataLine(details, 'Stop reason', metadata.stop_reason || '');
        content.appendChild(details);
        return;
    }
    appendMetadataLine(details, 'Calculator used', metadata.tool_used ? 'Yes' : 'No');
    appendMetadataLine(details, 'RAG used', metadata.rag_used ? `Yes (${metadata.rag_matches?.length || 0} match(es))` : 'No');
    appendMetadataLine(details, 'Context / new token limit', `${metadata.max_length} / ${metadata.max_new_tokens}`);
    appendMetadataLine(details, 'Best-of-N', metadata.best_of_n);
    if (metadata.generation) {
        appendMetadataLine(
            details,
            'Sampling',
            `temp ${metadata.generation.temperature}; calibration ${metadata.generation.calibration_temperature}; top-k ${metadata.generation.top_k}; top-p ${metadata.generation.top_p}`
        );
    }
    if (metadata.accepted_candidate) {
        const accepted = metadata.accepted_candidate;
        appendMetadataLine(
            details,
            'Accepted candidate',
            `#${accepted.index} (${accepted.stage}; score ${formatScore(accepted.score, 4)})`
        );
    }
    (metadata.candidate_runs || []).forEach((run) => {
        const scores = (run.candidates || [])
            .map((candidate) => `${candidate.selected ? '*' : ''}#${candidate.index} ${formatScore(candidate.score, 3)}`)
            .join(' · ');
        appendMetadataLine(
            details,
            `Candidates · ${run.stage}`,
            `${run.prompt_tokens} prompt tokens; accepted #${run.accepted_candidate} / ${run.candidate_count}: ${scores}`
        );
    });
    content.appendChild(details);
}

function formatScore(value, digits) {
    return Number.isFinite(value) ? value.toFixed(digits) : 'n/a';
}

function appendMetadataLine(parent, label, value) {
    const row = document.createElement('div');
    row.className = 'metadata-line';
    const labelElement = document.createElement('span');
    labelElement.className = 'metadata-label';
    labelElement.textContent = label;
    const valueElement = document.createElement('span');
    valueElement.className = 'metadata-value';
    valueElement.textContent = value ?? '';
    row.append(labelElement, valueElement);
    parent.appendChild(row);
}

function addLoadingIndicator(assistantId, text = 'Generating…') {
    const content = document.getElementById(`message-content-${assistantId}`);
    if (!content) return;
    const loading = document.createElement('div');
    loading.className = 'loading';
    loading.id = `loading-${assistantId}`;
    const spinner = document.createElement('div');
    spinner.className = 'spinner';
    const label = document.createElement('span');
    label.textContent = text;
    loading.append(spinner, label);
    content.appendChild(loading);
}

function setLoadingText(assistantId, text) {
    const label = document.querySelector(`#loading-${CSS.escape(assistantId)} span`);
    if (label) label.textContent = text;
    else addLoadingIndicator(assistantId, text);
}

function removeLoadingIndicator(assistantId) {
    document.getElementById(`loading-${assistantId}`)?.remove();
}

function formatDate(value, includeTime = false) {
    if (!value) return '';
    const date = new Date(value);
    return new Intl.DateTimeFormat(undefined, includeTime
        ? { dateStyle: 'medium', timeStyle: 'short' }
        : { dateStyle: 'medium' }).format(date);
}

function scrollToBottom() {
    messagesContainer.scrollTop = messagesContainer.scrollHeight;
}

loadModels();
initializeHistory();
loadVoices();
