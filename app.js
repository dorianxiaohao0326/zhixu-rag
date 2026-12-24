(() => {
  'use strict';

  const API_BASE = `${window.location.pathname.replace(/\/+$/, '')}/api/v1`;
  const BOOK_COLORS = ['#263d55', '#5a332c', '#3f4f38', '#6a5130', '#34343a', '#63363d', '#274a44', '#75634a', '#4a3b5c', '#71513a'];
  const VIEW_META = {
    ask: ['01 / 提问', '向书架提问'],
    library: ['02 / 书架', '我的书架'],
    mindmap: ['03 / 导图', '看清一本书的结构'],
    import: ['04 / 导入', '把资料放上书架'],
    settings: ['05 / 设置', '模型设置']
  };

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
  const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
  const escapeHtml = (value = '') => String(value)
    .replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;').replaceAll("'", '&#039;');
  const formatNumber = (value) => new Intl.NumberFormat('zh-CN').format(Number(value) || 0);
  const formatDate = (value) => {
    const date = new Date(value);
    return Number.isNaN(date.getTime()) ? '—' : new Intl.DateTimeFormat('zh-CN', {
      month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit'
    }).format(date);
  };
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const pick = (object, keys, fallback = undefined) => {
    for (const key of keys) {
      if (object && object[key] !== undefined && object[key] !== null) return object[key];
    }
    return fallback;
  };

  const state = {
    kb: null,
    documents: [],
    conversations: [],
    activeConversation: null,
    selectedDocumentIds: [],
    platform: {},
    modelConfig: { baseUrl: 'https://api.deepseek.com', model: 'deepseek-chat', apiKeyConfigured: false, apiKeyMasked: '', source: 'local' },
    mode: 'answer',
    documentContents: new Map(),
    mindMaps: [],
    activeMindMap: null,
    mindMapDocId: '',
    mindMapNodeId: '',
    mindMapCollapsed: new Set(),
    mindMapLoaded: false,
    mindMapLoading: false,
    mindMapGenerating: false,
    mindMapError: '',
    mindMapTransform: { x: 36, y: 36, k: 1 },
    mindMapLayout: null
  };
  let currentView = 'ask';
  let isSending = false;
  let toastTimer = null;
  let scopeTimer = null;
  let scopeEndpointAvailable = true;

  const elements = {
    appShell: $('#appShell'),
    conversationList: $('#conversationList'),
    documentList: $('#documentList'),
    messageList: $('#messageList'),
    emptyState: $('#emptyState'),
    chatScroll: $('#chatScroll'),
    questionInput: $('#questionInput'),
    sendBtn: $('#sendBtn'),
    toast: $('#toast'),
    sourceDrawer: $('#sourceDrawer'),
    mindMapDocSelect: $('#mindMapDocSelect'),
    mindMapList: $('#mindMapList'),
    mindMapSvg: $('#mindMapSvg'),
    mindMapCanvasWrap: $('#mindMapCanvasWrap'),
    mindMapEmpty: $('#mindMapEmpty'),
    mindMapDetail: $('#mindMapDetail')
  };

  function showToast(message) {
    clearTimeout(toastTimer);
    elements.toast.textContent = message;
    elements.toast.hidden = false;
    toastTimer = setTimeout(() => { elements.toast.hidden = true; }, 4200);
  }

  async function api(path, options = {}) {
    const method = options.method || 'GET';
    const headers = { Accept: options.accept || 'application/json', ...(options.headers || {}) };
    let body = options.body;
    if (body !== undefined && !(body instanceof FormData)) {
      headers['Content-Type'] = 'application/json';
      body = JSON.stringify(body);
    }
    let response;
    try {
      response = await fetch(`${API_BASE}/${path.replace(/^\//, '')}`, {
        method, headers, body, credentials: 'same-origin', signal: options.signal
      });
    } catch (error) {
      if (error?.name === 'AbortError') throw error;
      const networkError = new Error('网络连接中断，请稍后重试。');
      networkError.code = 'network_error';
      throw networkError;
    }
    if (options.raw) {
      if (!response.ok) throw await responseError(response, path);
      return response;
    }
    const text = await response.text();
    let data = {};
    if (text) {
      try { data = JSON.parse(text); } catch { data = { message: text }; }
    }
    if (!response.ok) throw makeApiError(response.status, data, path);
    return data;
  }

  function makeApiError(status, data = {}, path = '') {
    const message = data.message || data.detail || data.error || `请求失败（${status}）`;
    const error = new Error(typeof message === 'string' ? message : `请求失败（${status}）`);
    error.status = status;
    error.data = data;
    return error;
  }

  async function responseError(response, path = '') {
    const text = await response.text().catch(() => '');
    let data = {};
    try { data = JSON.parse(text); } catch { if (text) data = { message: text.slice(0, 240) }; }
    return makeApiError(response.status, data, path);
  }

  function scopeStorageKey() {
    return 'zhixu-local-scope';
  }

  function applyBootstrap(data) {
    state.kb = data.kb || state.kb;
    state.documents = data.documents || [];
    state.conversations = data.conversations || [];
    state.platform = data.platform || state.platform || {};
    state.modelConfig = normalizeModelConfig(data.modelConfig || data.platform || {}, state.modelConfig);

    let selected = null;
    try {
      const stored = JSON.parse(localStorage.getItem(scopeStorageKey()) || 'null');
      if (Array.isArray(stored)) selected = stored;
    } catch { selected = null; }
    if (!selected) selected = data.kb?.selectedDocumentIds || state.documents.map((doc) => doc.id);
    state.selectedDocumentIds = selected.filter((id) => state.documents.some((doc) => doc.id === id));
    if (state.activeConversation && !state.conversations.some((item) => item.id === state.activeConversation.id)) {
      state.activeConversation = null;
    }
    renderAll();
  }

  async function loadBootstrap() {
    const data = await api('bootstrap');
    applyBootstrap(data);
    return data;
  }

  function renderAll() {
    renderModelStatus();
    renderConversations();
    renderMessages(false);
    renderLibrary();
    renderMindMap();
    renderSettings();
    setView(currentView, false);
    updateScopeSummary();
    setControlsEnabled();
  }

  function normalizeModelConfig(raw = {}, fallback = {}) {
    const source = raw.modelConfig || raw;
    return {
      baseUrl: source.baseUrl || source.base_url || fallback.baseUrl || 'https://api.deepseek.com',
      model: source.model || source.modelName || fallback.model || 'deepseek-chat',
      apiKeyConfigured: Boolean(source.apiKeyConfigured ?? source.configured ?? source.available ?? fallback.apiKeyConfigured),
      apiKeyMasked: source.apiKeyMasked || source.maskedApiKey || fallback.apiKeyMasked || '',
      source: source.source || fallback.source || 'local'
    };
  }

  function modelConfigured() {
    return Boolean(state.modelConfig?.apiKeyConfigured || state.platform?.available || state.platform?.configured);
  }

  function renderModelStatus() {
    const config = state.modelConfig || {};
    const configured = modelConfigured();
    const model = config.model || state.platform?.modelName || '未设置模型';
    $('#sideModel').textContent = model;
    $('#sideModelStatus').textContent = configured ? 'API Key 已配置' : '尚未配置 API Key';
    $('#topModel').textContent = model;
    $('#topModelStatus').textContent = configured ? '已配置' : '未配置';
    $('#modelNotice').hidden = configured;
    $('#settingsStatus').textContent = configured ? `${model} · 已配置` : '尚未配置 API Key';
    $('#settingsSource').textContent = config.source === 'env' ? '.env 文件' : '本地设置';
  }

  function setView(view, focusMain = true) {
    if (!VIEW_META[view]) view = 'ask';
    currentView = view;
    $$('.view').forEach((section) => { section.hidden = section.id !== `view-${view}`; });
    $$('[data-view]').forEach((button) => {
      const active = button.dataset.view === view;
      button.classList.toggle('is-active', active);
      if (button.closest('.side-nav') || button.closest('.mobile-nav')) {
        button.setAttribute('aria-current', active ? 'page' : 'false');
      }
    });
    $('#viewKicker').textContent = VIEW_META[view][0];
    $('#viewTitle').textContent = view === 'library' ? (state.kb?.name || VIEW_META[view][1]) : VIEW_META[view][1];
    if (view === 'mindmap') {
      loadMindMaps().then(() => requestAnimationFrame(() => fitMindMap(false))).catch(() => {});
    }
    if (view === 'settings') loadModelConfig().catch(() => {});
    if (focusMain) window.scrollTo({ top: 0, behavior: 'smooth' });
  }

  function updateScopeSummary() {
    const total = state.documents.length;
    const selected = state.selectedDocumentIds.length;
    const text = !total
      ? '书架还是空的。先导入一份资料，再回来提问。'
      : selected === total
        ? `当前范围：全部 ${total} 份资料。`
        : `当前范围：${selected} / ${total} 份资料。`;
    $('#scopeSummary').textContent = text;
    $('#scopeButton').textContent = selected ? `书架范围 · ${selected} 份` : '书架范围 · 未选择';
  }

  function saveScope() {
    try { localStorage.setItem(scopeStorageKey(), JSON.stringify(state.selectedDocumentIds)); } catch { /* 本地保存失败不阻断使用 */ }
    updateScopeSummary();
    if (!state.kb?.id || !scopeEndpointAvailable) return;
    clearTimeout(scopeTimer);
    scopeTimer = setTimeout(async () => {
      try {
        await api(`knowledge-bases/${encodeURIComponent(state.kb.id)}/scope`, {
          method: 'PATCH',
          body: { selectedDocumentIds: [...state.selectedDocumentIds] }
        });
      } catch (error) {
        if ([404, 405, 501].includes(error.status)) scopeEndpointAvailable = false;
      }
    }, 450);
  }

  /* ---------- 模型设置 ---------- */
  let modelConfigLoading = false;
  let modelConfigBusy = false;

  function renderSettings() {
    const config = state.modelConfig || {};
    const envManaged = config.source === 'env';
    const baseInput = $('#modelBaseUrl');
    const modelInput = $('#modelName');
    const keyInput = $('#modelApiKey');
    if (document.activeElement !== baseInput) baseInput.value = config.baseUrl || '';
    if (document.activeElement !== modelInput) modelInput.value = config.model || '';
    keyInput.value = '';
    keyInput.placeholder = config.apiKeyConfigured ? '已保存，输入新 Key 可替换' : '粘贴你的 API Key';
    $('#apiKeyHint').textContent = config.apiKeyConfigured
      ? `已保存：${config.apiKeyMasked || '••••••••'}。留空保存不会清除现有 Key。`
      : '尚未保存 Key。保存后这里只显示掩码。';
    $('#envNotice').hidden = !envManaged;
    [baseInput, modelInput, keyInput, $('#saveModelBtn'), $('#testModelBtn'), $('#clearKeyBtn')]
      .forEach((element) => { element.disabled = envManaged || modelConfigBusy; });
    $('#clearKeyBtn').disabled = envManaged || modelConfigBusy || !config.apiKeyConfigured;
    renderModelStatus();
  }

  function setSettingsMessage(message = '', isError = false) {
    const element = $('#settingsMessage');
    element.textContent = message;
    element.classList.toggle('is-error', isError);
  }

  async function loadModelConfig() {
    if (modelConfigLoading) return state.modelConfig;
    modelConfigLoading = true;
    try {
      const data = await api('model-config');
      state.modelConfig = normalizeModelConfig(data, state.modelConfig);
      state.platform = { ...state.platform, modelName: state.modelConfig.model, available: state.modelConfig.apiKeyConfigured };
      renderSettings();
      return state.modelConfig;
    } catch (error) {
      setSettingsMessage(error.message || '模型配置读取失败。', true);
      throw error;
    } finally {
      modelConfigLoading = false;
    }
  }

  function modelFormValues() {
    return {
      baseUrl: $('#modelBaseUrl').value.trim(),
      model: $('#modelName').value.trim(),
      apiKey: $('#modelApiKey').value.trim()
    };
  }

  async function saveModelConfig(clearApiKey = false) {
    if (state.modelConfig?.source === 'env' || modelConfigBusy) return;
    const values = modelFormValues();
    if (!values.baseUrl || !values.model) {
      setSettingsMessage('请填写 API 地址和模型名。', true);
      return;
    }
    modelConfigBusy = true;
    renderSettings();
    setSettingsMessage(clearApiKey ? '正在清除 Key…' : '正在保存…');
    try {
      const data = await api('model-config', {
        method: 'PUT',
        body: { baseUrl: values.baseUrl, model: values.model, apiKey: clearApiKey ? '' : values.apiKey, clearApiKey }
      });
      state.modelConfig = normalizeModelConfig(data, { ...state.modelConfig, ...values, apiKeyConfigured: clearApiKey ? false : (values.apiKey ? true : state.modelConfig.apiKeyConfigured), apiKeyMasked: clearApiKey ? '' : state.modelConfig.apiKeyMasked });
      state.platform = { ...state.platform, modelName: state.modelConfig.model, available: state.modelConfig.apiKeyConfigured };
      await loadModelConfig().catch(() => {});
      setSettingsMessage(clearApiKey ? 'API Key 已清除。查原文仍可使用。' : '已保存。可以测试连接，或回到提问页。');
      showToast(clearApiKey ? 'API Key 已清除。' : '模型配置已保存。');
    } catch (error) {
      setSettingsMessage(error.message || '保存失败，请检查填写内容。', true);
    } finally {
      modelConfigBusy = false;
      renderSettings();
    }
  }

  async function testModelConfig() {
    if (state.modelConfig?.source === 'env' || modelConfigBusy) return;
    const values = modelFormValues();
    const saved = state.modelConfig || {};
    if (values.apiKey || values.baseUrl !== saved.baseUrl || values.model !== saved.model) {
      setSettingsMessage('表单有未保存的修改，请先保存再测试连接。', true);
      return;
    }
    if (!saved.apiKeyConfigured) {
      setSettingsMessage('还没有保存 API Key。填写并保存后再测试。', true);
      return;
    }
    modelConfigBusy = true;
    renderSettings();
    setSettingsMessage('正在测试连接…');
    try {
      const data = await api('model-config/test', { method: 'POST' });
      const message = data.message || (data.ok === false ? '连接失败，请检查地址、模型名和 Key。' : '连接正常，模型可以响应。');
      setSettingsMessage(message, data.ok === false);
      if (data.ok !== false) showToast('模型连接正常。');
    } catch (error) {
      setSettingsMessage(error.message || '连接失败，请检查地址、模型名和 Key。', true);
    } finally {
      modelConfigBusy = false;
      renderSettings();
    }
  }

  /* ---------- 书架 ---------- */
  function statusInfo(status) {
    if (['ready', 'completed', 'succeeded'].includes(status)) return ['可检索', 'is-ready'];
    if (['failed', 'error'].includes(status)) return ['处理失败', 'is-error'];
    return ['处理中', 'is-working'];
  }

  function hashText(text) {
    let hash = 0;
    for (const char of String(text)) hash = ((hash << 5) - hash + char.charCodeAt(0)) | 0;
    return Math.abs(hash);
  }

  function bookHtml(doc) {
    const selected = state.selectedDocumentIds.includes(doc.id);
    const [statusLabel, statusClass] = statusInfo(doc.status);
    const title = cleanDocumentTitle(doc.title || '未命名资料');
    const format = (String(doc.title || '').match(/\.([a-z0-9]+)$/i)?.[1] || '文本').toUpperCase();
    return `<article class="book-slot ${selected ? 'is-selected' : ''}">
      <button type="button" class="book" data-preview-doc="${escapeHtml(doc.id)}"
        aria-label="打开《${escapeHtml(doc.title || '未命名资料')}》原文">
        <span class="book-kicker">${escapeHtml(format)} · ${formatDate(doc.createdAt)}</span>
        <span class="book-title">${escapeHtml(title)}</span>
        <span class="book-preview">${escapeHtml(doc.error || doc.previewText || '暂无预览')}</span>
        <span class="book-meta"><span class="book-status ${statusClass}"><i></i>${escapeHtml(statusLabel)}</span><span>${formatNumber(doc.charCount || 0)} 字符</span></span>
      </button>
      <div class="book-actions">
        <label class="book-select">
          <input type="checkbox" data-select-doc="${escapeHtml(doc.id)}" ${selected ? 'checked' : ''}>
          <span>${selected ? '已加入检索' : '加入检索'}</span>
        </label>
        <button type="button" class="book-delete" data-delete-doc="${escapeHtml(doc.id)}" aria-label="删除《${escapeHtml(doc.title || '未命名资料')}》">
          <svg><use href="#i-trash"></use></svg>
        </button>
      </div>
    </article>`;
  }

  function renderLibrary() {
    const query = ($('#docSearch')?.value || '').trim().toLowerCase();
    const docs = state.documents.filter((doc) => !query || `${doc.title}\n${doc.previewText || ''}`.toLowerCase().includes(query));
    const totalChars = state.documents.reduce((sum, doc) => sum + (Number(doc.charCount) || 0), 0);
    $('#kbName').textContent = state.kb?.name || '我的书架';
    $('#libraryStats').textContent = `${state.documents.length} 份资料 · ${formatNumber(totalChars)} 字符 · 已选 ${state.selectedDocumentIds.length} 份`;
    $('#shelfCount').textContent = `${docs.length} 册`;
    elements.documentList.innerHTML = docs.length ? docs.map(bookHtml).join('') : `<div class="shelf-empty">
      <strong>${state.documents.length ? '没有找到这本书。' : '书架还是空的。'}</strong>
      <p>${state.documents.length ? '换一个书名或关键词再找。' : '导入第一份资料，它会出现在这里。'}</p>
      ${state.documents.length ? '' : '<button type="button" class="button button-dark" data-view="import">导入资料</button>'}
    </div>`;
    updateScopeSummary();
  }

  /* ---------- 思维导图 ---------- */
  const MIND_MAP_TYPES = {
    root: '全书', chapter: '章节', section: '章节', concept: '概念', definition: '定义',
    formula: '公式', pitfall: '易错点', mistake: '易错点', example: '例题', exercise: '例题',
    章节: '章节', 概念: '概念', 定义: '定义', 公式: '公式', 易错点: '易错点', 例题: '例题'
  };
  let mindMapProgressTimer = null;
  let mindMapDragMoved = false;

  function cleanDocumentTitle(title = '') {
    return String(title || '未命名资料').replace(/\.(md|markdown|txt|pdf|docx?|csv|json|html?)$/i, '');
  }

  function readyDocuments() {
    return state.documents.filter((doc) => ['ready', 'completed', 'succeeded'].includes(doc.status));
  }

  function normalizeNodeState(value) {
    if (['known', 'mastered', 'understood', 'done', '已懂'].includes(value)) return 'known';
    if (['unknown', 'confused', 'unclear', '不懂'].includes(value)) return 'unknown';
    return '';
  }

  function normalizeMindMapNode(raw = {}, path = 'root') {
    const children = Array.isArray(raw.children) ? raw.children : [];
    return {
      ...raw,
      id: String(raw.id || path),
      title: String(raw.title || raw.name || '未命名节点'),
      type: String(raw.type || (path === 'root' ? 'root' : 'concept')),
      summary: String(raw.summary || raw.description || ''),
      sourceChunkIds: Array.isArray(raw.sourceChunkIds) ? raw.sourceChunkIds.map(String) : [],
      sourceExcerpt: String(raw.sourceExcerpt || raw.excerpt || ''),
      children: children.map((child, index) => normalizeMindMapNode(child, `${path}-${index}`))
    };
  }

  function normalizeMindMap(raw = {}) {
    const treeRaw = raw.tree || raw.root || raw.data?.tree || null;
    const statesRaw = raw.nodeStates || raw.states || {};
    const nodeStates = {};
    Object.entries(statesRaw || {}).forEach(([id, value]) => {
      const normalized = normalizeNodeState(value);
      if (normalized) nodeStates[String(id)] = normalized;
    });
    return {
      ...raw,
      id: String(raw.id || ''),
      documentId: String(raw.documentId || raw.docId || raw.document_id || ''),
      title: String(raw.title || ''),
      tree: treeRaw ? normalizeMindMapNode(treeRaw) : null,
      nodeStates,
      createdAt: raw.createdAt || raw.created_at || '',
      updatedAt: raw.updatedAt || raw.updated_at || ''
    };
  }

  function extractMindMap(data) {
    return normalizeMindMap(data?.mindMap || data?.map || data?.data || data || {});
  }

  function extractMindMapList(data) {
    const list = Array.isArray(data) ? data : data?.mindMaps || data?.maps || data?.items || data?.data || [];
    return (Array.isArray(list) ? list : []).map(normalizeMindMap).filter((map) => map.id);
  }

  function countMindMapNodes(node) {
    if (!node) return 0;
    return 1 + (node.children || []).reduce((sum, child) => sum + countMindMapNodes(child), 0);
  }

  function findMindMapNode(node, id) {
    if (!node) return null;
    if (String(node.id) === String(id)) return node;
    for (const child of node.children || []) {
      const found = findMindMapNode(child, id);
      if (found) return found;
    }
    return null;
  }

  function mindMapTypeLabel(type) {
    return MIND_MAP_TYPES[type] || MIND_MAP_TYPES[String(type).toLowerCase()] || '概念';
  }

  function mindMapTypeClass(type) {
    const label = mindMapTypeLabel(type);
    return { 全书: 'root', 章节: 'chapter', 概念: 'concept', 定义: 'definition', 公式: 'formula', 易错点: 'pitfall', 例题: 'example' }[label] || 'concept';
  }

  function truncateSvgText(text, maxWidth, fontSize = 15) {
    const value = String(text || '');
    let width = 0;
    let result = '';
    for (const char of value) {
      const charWidth = /[\u3400-\u9fff\uff00-\uffef]/.test(char) ? fontSize : fontSize * 0.58;
      if (width + charWidth > maxWidth) return `${result}…`;
      result += char;
      width += charWidth;
    }
    return result;
  }

  function activeMindMapDocument() {
    return state.documents.find((doc) => doc.id === state.mindMapDocId)
      || state.documents.find((doc) => doc.id === state.activeMindMap?.documentId)
      || null;
  }

  function upsertMindMap(map) {
    if (!map?.id) return;
    const index = state.mindMaps.findIndex((item) => item.id === map.id);
    if (index >= 0) state.mindMaps[index] = { ...state.mindMaps[index], ...map };
    else state.mindMaps.unshift(map);
  }

  async function loadMindMaps(force = false) {
    if (state.mindMapLoading || (state.mindMapLoaded && !force)) {
      renderMindMap();
      return;
    }
    state.mindMapLoading = true;
    state.mindMapError = '';
    renderMindMap();
    try {
      const data = await api('mind-maps');
      state.mindMaps = extractMindMapList(data);
      state.mindMapLoaded = true;
      const ready = readyDocuments();
      if (!state.mindMapDocId || !ready.some((doc) => doc.id === state.mindMapDocId)) {
        state.mindMapDocId = state.activeMindMap?.documentId || ready[0]?.id || '';
      }
      const preferred = state.mindMaps.find((map) => map.documentId === state.mindMapDocId) || state.mindMaps[0];
      if (preferred && (!state.activeMindMap || force)) await selectMindMap(preferred.id, false);
      else renderMindMap();
    } catch (error) {
      state.mindMapLoaded = true;
      state.mindMapError = error.message || '导图读取失败。';
      state.mindMapErrorStatus = error.status || 0;
      renderMindMap();
      showToast(state.mindMapError);
    } finally {
      state.mindMapLoading = false;
      renderMindMap();
    }
  }

  async function selectMindMap(mapId, fit = true) {
    let map = state.mindMaps.find((item) => item.id === mapId);
    if (!map) return;
    if (!map.tree) {
      state.mindMapLoading = true;
      renderMindMap();
      try {
        map = extractMindMap(await api(`mind-maps/${encodeURIComponent(mapId)}`));
        upsertMindMap(map);
      } catch (error) {
        state.mindMapError = error.message || '导图读取失败。';
        state.mindMapErrorStatus = error.status || 0;
        showToast(state.mindMapError);
      } finally {
        state.mindMapLoading = false;
      }
    }
    state.activeMindMap = map;
    if (map.documentId) state.mindMapDocId = map.documentId;
    state.mindMapNodeId = map.tree?.id || '';
    state.mindMapCollapsed.clear();
    state.mindMapError = '';
    renderMindMap();
    if (fit) requestAnimationFrame(() => fitMindMap(false));
  }

  async function selectMindMapDocument(docId) {
    state.mindMapDocId = docId;
    state.mindMapError = '';
    const map = state.mindMaps.find((item) => item.documentId === docId);
    if (map) await selectMindMap(map.id);
    else {
      state.activeMindMap = null;
      state.mindMapNodeId = '';
      state.mindMapCollapsed.clear();
      renderMindMap();
    }
  }

  async function generateMindMap() {
    const doc = readyDocuments().find((item) => item.id === state.mindMapDocId) || readyDocuments()[0];
    if (!doc || state.mindMapGenerating) return;
    if (!modelConfigured()) {
      showToast('生成导图需要先配置自己的 API Key。');
      setView('settings');
      return;
    }
    state.mindMapDocId = doc.id;
    const existing = state.mindMaps.find((map) => map.documentId === doc.id);
    const steps = ['正在梳理章节…', '正在标出概念、公式与易错点…', '正在把节点对回原文…'];
    let step = 0;
    state.mindMapGenerating = true;
    state.mindMapError = '';
    state.mindMapStatusText = steps[0];
    renderMindMap();
    clearInterval(mindMapProgressTimer);
    mindMapProgressTimer = setInterval(() => {
      step = Math.min(step + 1, steps.length - 1);
      state.mindMapStatusText = steps[step];
      const status = $('#mindMapStatus');
      if (status) status.textContent = steps[step];
      const emptyText = $('#mindMapEmpty p');
      if (emptyText && !state.activeMindMap?.tree) emptyText.textContent = steps[step];
    }, 2600);
    try {
      const data = await api(`documents/${encodeURIComponent(doc.id)}/mind-map`, {
        method: 'POST',
        body: { force: Boolean(existing) }
      });
      const map = extractMindMap(data);
      if (!map.documentId) map.documentId = doc.id;
      state.mindMapLoaded = true;
      if (map.id) {
        upsertMindMap(map);
        await selectMindMap(map.id);
      } else {
        state.activeMindMap = map;
        state.mindMapNodeId = map.tree?.id || '';
        state.mindMapCollapsed.clear();
        renderMindMap();
        requestAnimationFrame(() => fitMindMap(false));
      }
      showToast(existing ? '导图已重新生成。' : '导图已生成。');
      loadBootstrap().catch(() => {});
    } catch (error) {
      state.mindMapError = error.message || '导图生成失败。';
      state.mindMapErrorStatus = error.status || 0;
      showToast(state.mindMapError);
    } finally {
      clearInterval(mindMapProgressTimer);
      state.mindMapGenerating = false;
      state.mindMapStatusText = '';
      renderMindMap();
    }
  }

  async function deleteMindMap() {
    const map = state.activeMindMap;
    if (!map?.id || !window.confirm('删除这份导图？资料本身不会被删除。')) return;
    try {
      await api(`mind-maps/${encodeURIComponent(map.id)}`, { method: 'DELETE' });
      state.mindMaps = state.mindMaps.filter((item) => item.id !== map.id);
      state.activeMindMap = null;
      state.mindMapNodeId = '';
      renderMindMap();
      showToast('导图已删除。');
    } catch (error) {
      showToast(error.message);
    }
  }

  function layoutMindMap(tree) {
    const nodes = [];
    const links = [];
    let leafIndex = 0;
    const rowHeight = 84;
    const columnWidth = 304;
    function visit(node, depth, parent = null) {
      const titleLength = [...node.title].length;
      const width = depth === 0 ? 248 : clamp(176 + Math.min(titleLength, 16) * 4, 188, 240);
      const height = depth === 0 ? 66 : 56;
      const item = { node, depth, parent, x: depth * columnWidth, y: 0, width, height };
      nodes.push(item);
      if (parent) links.push({ from: parent, to: item });
      const children = state.mindMapCollapsed.has(node.id) ? [] : (node.children || []);
      if (!children.length) {
        item.y = leafIndex * rowHeight;
        leafIndex += 1;
      } else {
        const childItems = children.map((child) => visit(child, depth + 1, item));
        item.y = (childItems[0].y + childItems[childItems.length - 1].y) / 2;
      }
      return item;
    }
    if (tree) visit(tree, 0);
    const width = nodes.reduce((max, item) => Math.max(max, item.x + item.width), 0);
    const height = nodes.reduce((max, item) => Math.max(max, item.y + item.height), 0);
    return { nodes, links, width, height };
  }

  function applyMindMapTransform() {
    const group = $('#mindMapViewport');
    const { x, y, k } = state.mindMapTransform;
    if (group) group.setAttribute('transform', `translate(${x} ${y}) scale(${k})`);
    const label = $('#mindMapZoomLabel');
    if (label) label.textContent = `${Math.round(k * 100)}%`;
  }

  function fitMindMap(animate = true) {
    const layout = state.mindMapLayout;
    const wrap = elements.mindMapCanvasWrap;
    if (!layout?.nodes.length || !wrap || currentView !== 'mindmap') return;
    const rect = wrap.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const k = clamp(Math.min((rect.width - 56) / layout.width, (rect.height - 56) / layout.height), 0.28, 1.08);
    state.mindMapTransform = {
      k,
      x: Math.max(24, (rect.width - layout.width * k) / 2),
      y: Math.max(24, (rect.height - layout.height * k) / 2)
    };
    elements.mindMapSvg.classList.toggle('is-animating', animate);
    applyMindMapTransform();
    if (animate) setTimeout(() => elements.mindMapSvg.classList.remove('is-animating'), 260);
  }

  function zoomMindMap(factor, centerX = null, centerY = null) {
    const wrap = elements.mindMapCanvasWrap;
    const rect = wrap.getBoundingClientRect();
    const cx = centerX ?? rect.width / 2;
    const cy = centerY ?? rect.height / 2;
    const old = state.mindMapTransform;
    const k = clamp(old.k * factor, 0.22, 2.4);
    state.mindMapTransform = {
      k,
      x: cx - ((cx - old.x) / old.k) * k,
      y: cy - ((cy - old.y) / old.k) * k
    };
    applyMindMapTransform();
  }

  function mindMapNodeHtml(item) {
    const { node, x, y, width, height, depth } = item;
    const stateValue = state.activeMindMap?.nodeStates?.[node.id] || '';
    const selected = state.mindMapNodeId === node.id;
    const hasChildren = Boolean(node.children?.length);
    const collapsed = state.mindMapCollapsed.has(node.id);
    const label = mindMapTypeLabel(node.type);
    const title = truncateSvgText(node.title, width - 34, depth === 0 ? 17 : 15);
    const mark = stateValue === 'known' ? '✓' : stateValue === 'unknown' ? '!' : '';
    return `<g class="mindmap-node is-${mindMapTypeClass(node.type)} ${selected ? 'is-selected' : ''} ${stateValue ? `is-${stateValue}` : ''}"
      transform="translate(${x} ${y})" tabindex="0" role="treeitem" aria-selected="${selected}"
      aria-expanded="${hasChildren ? String(!collapsed) : 'false'}"
      data-map-node="${escapeHtml(node.id)}" aria-label="${escapeHtml(label)}：${escapeHtml(node.title)}">
      <rect class="mindmap-node-box" width="${width}" height="${height}" rx="2"></rect>
      <rect class="mindmap-node-rule" x="0" y="0" width="4" height="${height}"></rect>
      <text class="mindmap-node-type" x="15" y="19">${escapeHtml(label)}</text>
      ${mark ? `<text class="mindmap-node-mark" x="${width - 16}" y="20" text-anchor="middle">${mark}</text>` : ''}
      <text class="mindmap-node-title" x="15" y="${depth === 0 ? 46 : 42}">${escapeHtml(title)}</text>
      ${hasChildren ? `<g class="mindmap-toggle" data-map-toggle="${escapeHtml(node.id)}" transform="translate(${width + 17} ${height / 2})" aria-hidden="true">
        <circle r="11"></circle><text y="4" text-anchor="middle">${collapsed ? '+' : '−'}</text>
      </g>` : ''}
    </g>`;
  }

  function renderMindMapCanvas() {
    const tree = state.activeMindMap?.tree;
    if (!tree) {
      state.mindMapLayout = null;
      elements.mindMapSvg.innerHTML = '';
      return;
    }
    const layout = layoutMindMap(tree);
    state.mindMapLayout = layout;
    const links = layout.links.map(({ from, to }) => {
      const x1 = from.x + from.width + (from.node.children?.length ? 28 : 0);
      const y1 = from.y + from.height / 2;
      const x2 = to.x;
      const y2 = to.y + to.height / 2;
      const bend = Math.max(44, (x2 - x1) * 0.48);
      return `<path class="mindmap-link" d="M ${x1} ${y1} C ${x1 + bend} ${y1}, ${x2 - bend} ${y2}, ${x2} ${y2}"></path>`;
    }).join('');
    elements.mindMapSvg.innerHTML = `<g id="mindMapViewport">${links}${layout.nodes.map(mindMapNodeHtml).join('')}</g>`;
    applyMindMapTransform();
  }

  function renderMindMapDetail() {
    const map = state.activeMindMap;
    const node = findMindMapNode(map?.tree, state.mindMapNodeId) || map?.tree;
    if (!map?.tree || !node) {
      elements.mindMapDetail.innerHTML = `<p class="folio">节点</p>
        <h3>还没有选中节点</h3>
        <p>生成导图后，点任意节点，这里会显示它的说明和原文依据。</p>`;
      return;
    }
    const stateValue = map.nodeStates?.[node.id] || '';
    const doc = activeMindMapDocument();
    elements.mindMapDetail.innerHTML = `
      <p class="folio">${escapeHtml(mindMapTypeLabel(node.type))}${stateValue === 'known' ? ' · 已懂' : stateValue === 'unknown' ? ' · 不懂' : ''}</p>
      <h3>${escapeHtml(node.title)}</h3>
      ${doc ? `<p class="mindmap-detail-doc">《${escapeHtml(cleanDocumentTitle(doc.title))}》</p>` : ''}
      <div class="mindmap-detail-block">
        <h4>说明</h4>
        <p>${escapeHtml(node.summary || '这一节点还没有补充说明，可以回到原文查看。')}</p>
      </div>
      <div class="mindmap-detail-block">
        <h4>原文摘录</h4>
        <blockquote>${escapeHtml(String(node.sourceExcerpt || '').replace(/^#{1,6}\s+/gm, '').replace(/\*\*([^*]+)\*\*/g, '$1') || '没有保存摘录。打开原文后可查看整份资料。')}</blockquote>
      </div>
      <div class="mindmap-detail-actions">
        <button type="button" class="button button-dark" data-map-action="source">打开原文</button>
        <button type="button" class="button button-line" data-map-action="ask">就这个节点提问</button>
        <div class="mindmap-state-actions">
          <button type="button" data-map-action="known" aria-pressed="${stateValue === 'known'}">标记已懂</button>
          <button type="button" data-map-action="unknown" aria-pressed="${stateValue === 'unknown'}">标记不懂</button>
        </div>
      </div>`;
  }

  function renderMindMap() {
    if (!elements.mindMapDocSelect) return;
    if (state.documents.length && state.activeMindMap?.documentId
      && !state.documents.some((doc) => doc.id === state.activeMindMap.documentId)) {
      state.mindMaps = state.mindMaps.filter((map) => map.id !== state.activeMindMap.id);
      state.activeMindMap = null;
      state.mindMapNodeId = '';
    }
    const ready = readyDocuments();
    if (!state.mindMapDocId || !ready.some((doc) => doc.id === state.mindMapDocId)) {
      state.mindMapDocId = state.activeMindMap?.documentId && ready.some((doc) => doc.id === state.activeMindMap.documentId)
        ? state.activeMindMap.documentId
        : ready[0]?.id || '';
    }
    elements.mindMapDocSelect.innerHTML = ready.length
      ? ready.map((doc) => `<option value="${escapeHtml(doc.id)}" ${doc.id === state.mindMapDocId ? 'selected' : ''}>${escapeHtml(cleanDocumentTitle(doc.title))}</option>`).join('')
      : `<option value="">${state.documents.length ? '资料处理完成后可生成导图' : '书架还是空的'}</option>`;
    elements.mindMapDocSelect.disabled = !ready.length || state.mindMapGenerating;

    const sortedMaps = [...state.mindMaps].sort((a, b) => String(b.updatedAt || b.createdAt).localeCompare(String(a.updatedAt || a.createdAt)));
    $('#mindMapCount').textContent = `${sortedMaps.length} 份`;
    elements.mindMapList.innerHTML = sortedMaps.length ? sortedMaps.map((map) => {
      const doc = state.documents.find((item) => item.id === map.documentId);
      const title = map.title || (doc ? `${cleanDocumentTitle(doc.title)}导图` : '未命名导图');
      const count = map.nodeCount || countMindMapNodes(map.tree);
      return `<button type="button" class="mindmap-list-item ${state.activeMindMap?.id === map.id ? 'is-active' : ''}" data-map-id="${escapeHtml(map.id)}">
        <strong>${escapeHtml(title)}</strong>
        <span>${count ? `${count} 个节点` : '点击查看'}${map.updatedAt || map.createdAt ? ` · ${formatDate(map.updatedAt || map.createdAt)}` : ''}</span>
      </button>`;
    }).join('') : '<p class="mindmap-list-empty">还没有导图。选一本书生成第一份。</p>';

    const doc = ready.find((item) => item.id === state.mindMapDocId);
    const existing = state.mindMaps.find((map) => map.documentId === state.mindMapDocId);
    const generateBtn = $('#mindMapGenerateBtn');
    generateBtn.disabled = !doc || state.mindMapGenerating || state.mindMapLoading;
    generateBtn.textContent = state.mindMapGenerating ? '正在生成…' : existing ? '重新生成' : '生成导图';
    $('#mindMapDeleteBtn').hidden = !state.activeMindMap?.id;
    $('#mindMapDeleteBtn').disabled = state.mindMapGenerating;

    const nodeCount = countMindMapNodes(state.activeMindMap?.tree);
    $('#mindMapMeta').textContent = state.activeMindMap?.tree && doc
      ? `《${cleanDocumentTitle(doc.title)}》 · ${nodeCount} 个节点。点节点回到原文，标记不懂的节点会留作复习线索。`
      : '选一本书，先看清结构，再逐个节点回到原文。';
    $('#mindMapStatus').textContent = state.mindMapGenerating
      ? state.mindMapStatusText || '正在梳理章节…'
      : state.mindMapLoading ? '正在读取已有导图…'
        : state.mindMapError || '';

    renderMindMapCanvas();
    renderMindMapDetail();

    const empty = elements.mindMapEmpty;
    if (state.activeMindMap?.tree) {
      empty.hidden = true;
      empty.innerHTML = '';
    } else {
      empty.hidden = false;
      if (!state.documents.length) {
        empty.innerHTML = `<h3>书架还是空的</h3><p>先导入一份讲义或教材，再回来生成导图。</p>
          <button type="button" class="button button-dark" data-view="import">导入资料</button>`;
      } else if (!ready.length) {
        empty.innerHTML = `<h3>资料还在处理</h3><p>等状态变成“可检索”，就能生成导图。</p>
          <button type="button" class="button button-line" data-view="library">回书架看看</button>`;
      } else if (state.mindMapGenerating) {
        empty.innerHTML = `<h3>正在生成导图</h3><p>${escapeHtml(state.mindMapStatusText || '正在梳理章节…')}</p>
          <div class="mindmap-progress" aria-hidden="true"><i></i></div>`;
      } else if (state.mindMapError) {
        empty.innerHTML = `<h3>这次没有完成</h3><p>${escapeHtml(state.mindMapError)}</p>
          ${modelConfigured()
            ? '<button type="button" class="button button-dark" data-map-retry>重试</button>'
            : '<button type="button" class="button button-dark" data-view="settings">配置模型</button>'}`;
      } else {
        empty.innerHTML = `<h3>这本书还没有导图</h3>
          <p>生成后会按章节、概念、定义、公式、易错点和例题展开，每个节点都能回到原文。</p>
          <button type="button" class="button button-dark" data-map-generate>生成导图</button>`;
      }
    }
  }

  async function setMindMapNodeState(nextState) {
    const map = state.activeMindMap;
    const node = findMindMapNode(map?.tree, state.mindMapNodeId);
    if (!map?.id || !node) return;
    const previous = map.nodeStates?.[node.id] || '';
    map.nodeStates ||= {};
    map.nodeStates[node.id] = nextState;
    renderMindMap();
    try {
      const data = await api(`mind-maps/${encodeURIComponent(map.id)}/node-state`, {
        method: 'PATCH',
        body: { nodeId: node.id, state: nextState }
      });
      const returned = extractMindMap(data);
      if (returned.id === map.id && Object.keys(returned.nodeStates).length) {
        map.nodeStates = returned.nodeStates;
        renderMindMap();
      }
      showToast(nextState === 'known' ? '已标记为已懂。' : '已标记为不懂，复习时优先看它。');
    } catch (error) {
      if (previous) map.nodeStates[node.id] = previous;
      else delete map.nodeStates[node.id];
      renderMindMap();
      showToast(error.message);
    }
  }

  async function openMindMapSource() {
    const map = state.activeMindMap;
    const node = findMindMapNode(map?.tree, state.mindMapNodeId);
    const doc = activeMindMapDocument();
    if (!node || !doc) return;
    const chunkId = node.sourceChunkIds?.[0] || '';
    let chunk = null;
    try {
      const data = await api(`documents/${encodeURIComponent(doc.id)}`);
      const content = data.document?.content || data.content || '';
      if (content) state.documentContents.set(doc.id, content);
      const chunks = data.chunks || data.document?.chunks || data.document?.segments || [];
      chunk = chunks.find((item) => String(item.id || item.chunkId) === String(chunkId)) || null;
    } catch (error) {
      showToast(error.message);
    }
    openSource(normalizeSource({
      docId: doc.id,
      docTitle: doc.title,
      headingPath: node.title,
      ordinal: chunk?.ordinal ?? chunk?.chunkOrdinal ?? '—',
      start: chunk?.start ?? chunk?.charStart ?? 0,
      end: chunk?.end ?? chunk?.charEnd ?? '',
      text: chunk?.text || chunk?.content || node.sourceExcerpt || '',
      excerpt: node.sourceExcerpt || chunk?.excerpt || chunk?.text || ''
    }), node.title);
  }

  function askMindMapNode() {
    const node = findMindMapNode(state.activeMindMap?.tree, state.mindMapNodeId);
    const doc = activeMindMapDocument();
    if (!node || !doc) return;
    state.selectedDocumentIds = [doc.id];
    saveScope();
    renderLibrary();
    state.mode = 'answer';
    $$('[data-mode]').forEach((button) => button.setAttribute('aria-selected', String(button.dataset.mode === 'answer')));
    const question = `请结合《${cleanDocumentTitle(doc.title)}》原文，讲清“${node.title}”：它是什么、为什么重要、容易错在哪里？`;
    elements.questionInput.value = question;
    autoResizeQuestion();
    setView('ask');
    if (!isSending) {
      elements.questionInput.value = '';
      autoResizeQuestion();
      submitQuestion(question);
    }
    else elements.questionInput.focus();
  }

  function bindMindMapEvents() {
    elements.mindMapDocSelect.addEventListener('change', () => selectMindMapDocument(elements.mindMapDocSelect.value));
    $('#mindMapGenerateBtn').addEventListener('click', generateMindMap);
    $('#mindMapDeleteBtn').addEventListener('click', deleteMindMap);
    $('#mindMapZoomIn').addEventListener('click', () => zoomMindMap(1.2));
    $('#mindMapZoomOut').addEventListener('click', () => zoomMindMap(1 / 1.2));
    $('#mindMapFit').addEventListener('click', () => fitMindMap(true));

    elements.mindMapList.addEventListener('click', (event) => {
      const item = event.target.closest('[data-map-id]');
      if (item) selectMindMap(item.dataset.mapId);
    });
    elements.mindMapEmpty.addEventListener('click', (event) => {
      if (event.target.closest('[data-map-generate], [data-map-retry]')) generateMindMap();
    });
    elements.mindMapDetail.addEventListener('click', (event) => {
      const action = event.target.closest('[data-map-action]')?.dataset.mapAction;
      if (action === 'source') openMindMapSource();
      if (action === 'ask') askMindMapNode();
      if (action === 'known' || action === 'unknown') setMindMapNodeState(action);
    });

    const wrap = elements.mindMapCanvasWrap;
    const pointers = new Map();
    let lastPoint = null;
    let pinchDistance = 0;
    wrap.addEventListener('pointerdown', (event) => {
      if (event.button !== undefined && event.button !== 0) return;
      pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
      lastPoint = { x: event.clientX, y: event.clientY };
      mindMapDragMoved = false;
      wrap.setPointerCapture?.(event.pointerId);
      wrap.classList.add('is-dragging');
    });
    wrap.addEventListener('pointermove', (event) => {
      if (!pointers.has(event.pointerId)) return;
      pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
      if (pointers.size === 2) {
        const [a, b] = [...pointers.values()];
        const distance = Math.hypot(a.x - b.x, a.y - b.y);
        if (pinchDistance) {
          const rect = wrap.getBoundingClientRect();
          zoomMindMap(distance / pinchDistance, (a.x + b.x) / 2 - rect.left, (a.y + b.y) / 2 - rect.top);
          mindMapDragMoved = true;
        }
        pinchDistance = distance;
        return;
      }
      if (!lastPoint) return;
      const dx = event.clientX - lastPoint.x;
      const dy = event.clientY - lastPoint.y;
      if (Math.abs(dx) + Math.abs(dy) > 2) mindMapDragMoved = true;
      state.mindMapTransform.x += dx;
      state.mindMapTransform.y += dy;
      lastPoint = { x: event.clientX, y: event.clientY };
      applyMindMapTransform();
    });
    const endPointer = (event) => {
      if (!mindMapDragMoved && event.type === 'pointerup') {
        const hit = document.elementFromPoint(event.clientX, event.clientY);
        const toggle = hit?.closest?.('[data-map-toggle]');
        const node = hit?.closest?.('[data-map-node]');
        if (toggle) {
          const id = toggle.dataset.mapToggle;
          if (state.mindMapCollapsed.has(id)) state.mindMapCollapsed.delete(id);
          else state.mindMapCollapsed.add(id);
          state.mindMapNodeId = id;
          renderMindMap();
        } else if (node) {
          state.mindMapNodeId = node.dataset.mapNode;
          renderMindMap();
        }
      }
      pointers.delete(event.pointerId);
      if (pointers.size < 2) pinchDistance = 0;
      if (!pointers.size) {
        lastPoint = null;
        wrap.classList.remove('is-dragging');
        setTimeout(() => { mindMapDragMoved = false; }, 0);
      }
    };
    wrap.addEventListener('pointerup', endPointer);
    wrap.addEventListener('pointercancel', endPointer);
    wrap.addEventListener('wheel', (event) => {
      if (!state.activeMindMap?.tree) return;
      event.preventDefault();
      const rect = wrap.getBoundingClientRect();
      zoomMindMap(event.deltaY < 0 ? 1.1 : 1 / 1.1, event.clientX - rect.left, event.clientY - rect.top);
    }, { passive: false });

    elements.mindMapSvg.addEventListener('click', (event) => {
      if (mindMapDragMoved) return;
      const toggle = event.target.closest('[data-map-toggle]');
      if (toggle) {
        const id = toggle.dataset.mapToggle;
        if (state.mindMapCollapsed.has(id)) state.mindMapCollapsed.delete(id);
        else state.mindMapCollapsed.add(id);
        state.mindMapNodeId = id;
        renderMindMap();
        return;
      }
      const node = event.target.closest('[data-map-node]');
      if (node) {
        state.mindMapNodeId = node.dataset.mapNode;
        renderMindMap();
        elements.mindMapSvg.querySelector(`[data-map-node="${CSS.escape(state.mindMapNodeId)}"]`)?.focus({ preventScroll: true });
      }
    });
    elements.mindMapSvg.addEventListener('keydown', (event) => {
      const nodeElement = event.target.closest?.('[data-map-node]');
      if (!nodeElement) return;
      const id = nodeElement.dataset.mapNode;
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        state.mindMapNodeId = id;
        renderMindMap();
        elements.mindMapSvg.querySelector(`[data-map-node="${CSS.escape(id)}"]`)?.focus({ preventScroll: true });
      }
      if (event.key === 'ArrowRight' && state.mindMapCollapsed.has(id)) {
        event.preventDefault();
        state.mindMapCollapsed.delete(id);
        renderMindMap();
      }
      if (event.key === 'ArrowLeft' && !state.mindMapCollapsed.has(id)) {
        const node = findMindMapNode(state.activeMindMap?.tree, id);
        if (node?.children?.length) {
          event.preventDefault();
          state.mindMapCollapsed.add(id);
          renderMindMap();
        }
      }
    });
  }

  /* ---------- 对话 ---------- */
  function renderConversations() {
    if (!state.conversations.length) {
      elements.conversationList.innerHTML = '<div class="empty-mini">还没有对话。提出第一个问题后会自动保存。</div>';
      return;
    }
    elements.conversationList.innerHTML = state.conversations.map((conversation) => `
      <div class="conversation-item ${conversation.id === state.activeConversation?.id ? 'is-active' : ''}"
        data-conversation-id="${escapeHtml(conversation.id)}" role="button" tabindex="0">
        <span>
          <strong>${escapeHtml(conversation.title || '新的对话')}</strong>
          <small>${formatDate(conversation.updatedAt || conversation.createdAt)} · ${conversation.messageCount ?? conversation.messages?.length ?? 0} 条</small>
        </span>
        <button type="button" class="conversation-delete" data-delete-conversation="${escapeHtml(conversation.id)}" aria-label="删除对话">
          <svg><use href="#i-trash"></use></svg>
        </button>
      </div>`).join('');
  }

  function normalizeSource(source = {}) {
    return {
      ...source,
      docId: source.docId || source.documentId,
      docTitle: source.docTitle || source.documentTitle || source.title || '未命名资料',
      headingPath: source.headingPath || source.heading || '',
      ordinal: source.ordinal ?? source.chunkOrdinal ?? '—',
      start: source.start ?? source.charStart ?? 0,
      end: source.end ?? source.charEnd ?? '',
      text: source.text || source.content || '',
      excerpt: source.excerpt || source.previewText || source.text || source.content || ''
    };
  }

  function normalizeSuggestions(value) {
    if (!Array.isArray(value)) return [];
    const seen = new Set();
    const questions = [];
    for (const item of value) {
      const question = String(
        typeof item === 'string' ? item : item?.question || item?.text || item?.title || ''
      ).trim();
      if (!question || seen.has(question)) continue;
      seen.add(question);
      questions.push(question);
      if (questions.length === 3) break;
    }
    return questions;
  }

  function normalizeMessage(message = {}) {
    const role = message.role || 'assistant';
    let type = message.type || message.mode;
    if (type === 'agent') type = 'answer';
    if (role === 'assistant' && !type) type = message.answerText || message.answer ? 'answer' : 'retrieval';
    return {
      ...message,
      id: message.id || `temp-${Date.now()}-${Math.random()}`,
      role,
      type,
      query: message.query || message.question || '',
      content: message.content || message.text || message.query || '',
      answerText: message.answerText || message.answer || (type === 'answer' ? (message.content || message.text || '') : ''),
      sources: (message.sources || message.citations || []).map(normalizeSource),
      suggestions: normalizeSuggestions(message.suggestions)
    };
  }

  function queryTerms(query) {
    const lower = String(query || '').toLowerCase();
    const terms = [...(lower.match(/[a-z0-9][a-z0-9_+.-]*/g) || [])];
    for (const run of lower.match(/[\u3400-\u9fff]+/g) || []) {
      if (run.length === 1) terms.push(run);
      for (let index = 0; index < run.length - 1; index += 1) terms.push(run.slice(index, index + 2));
    }
    return [...new Set(terms)].filter((term) => term.length >= 2).sort((a, b) => b.length - a.length).slice(0, 18);
  }

  function highlightText(text, query) {
    const source = String(text || '');
    const lower = source.toLowerCase();
    const intervals = [];
    for (const term of queryTerms(query)) {
      let position = lower.indexOf(term);
      while (position >= 0) {
        intervals.push([position, position + term.length]);
        position = lower.indexOf(term, position + Math.max(1, term.length));
      }
    }
    if (!intervals.length) return escapeHtml(source);
    intervals.sort((a, b) => a[0] - b[0] || b[1] - a[1]);
    const merged = [];
    for (const interval of intervals) {
      const previous = merged[merged.length - 1];
      if (previous && interval[0] <= previous[1]) previous[1] = Math.max(previous[1], interval[1]);
      else merged.push([...interval]);
    }
    let html = '';
    let cursor = 0;
    for (const [start, end] of merged) {
      html += escapeHtml(source.slice(cursor, start));
      html += `<mark>${escapeHtml(source.slice(start, end))}</mark>`;
      cursor = end;
    }
    return html + escapeHtml(source.slice(cursor));
  }

  function renderAnswerText(text, messageId) {
    const lines = String(text || '').split('\n');
    let html = '';
    let listOpen = false;
    let tableRows = [];
    const inline = (value) => escapeHtml(value)
      .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
      .replace(/\[(\d+)\]/g, `<button type="button" class="citation-ref" data-citation="$1" data-message-id="${escapeHtml(messageId)}" aria-label="查看出处 $1">$1</button>`);
    const closeList = () => { if (listOpen) { html += '</ul>'; listOpen = false; } };
    const flushTable = () => {
      if (!tableRows.length) return;
      const rows = tableRows.filter((row) => !/^\|?[\s:|-]+\|?$/.test(row));
      if (rows.length) {
        html += '<table>';
        rows.forEach((row, rowIndex) => {
          const cells = row.replace(/^\||\|$/g, '').split('|').map((cell) => cell.trim());
          html += '<tr>' + cells.map((cell) => rowIndex === 0 ? `<th>${inline(cell)}</th>` : `<td>${inline(cell)}</td>`).join('') + '</tr>';
        });
        html += '</table>';
      }
      tableRows = [];
    };
    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (line.startsWith('|')) { closeList(); tableRows.push(line); continue; }
      flushTable();
      if (!line) { closeList(); continue; }
      if (line.startsWith('### ')) { closeList(); html += `<h3>${inline(line.slice(4))}</h3>`; }
      else if (line.startsWith('- ')) {
        if (!listOpen) { html += '<ul>'; listOpen = true; }
        html += `<li>${inline(line.slice(2))}</li>`;
      } else { closeList(); html += `<p>${inline(line)}</p>`; }
    }
    closeList();
    flushTable();
    return html;
  }

  function sourceListHtml(message) {
    if (!message.sources?.length) return '';
    return `<div class="source-list">
      <div class="source-list-title">出处</div>
      ${message.sources.map((source, index) => `
        <button type="button" class="source-item" data-source-index="${index}" data-message-id="${escapeHtml(message.id)}">
          <span class="source-index">[${index + 1}]</span>
          <span>
            <strong>${escapeHtml(source.docTitle)}${source.headingPath ? ` · ${escapeHtml(source.headingPath)}` : ''}</strong>
            <p>${highlightText(source.excerpt, message.query || '')}</p>
          </span>
        </button>`).join('')}
    </div>`;
  }

  function suggestionsHtml(message) {
    const questions = normalizeSuggestions(message.suggestions);
    if (!questions.length) return '';
    return `<section class="suggestion-list" aria-label="继续问">
      <div class="suggestion-list-title">继续问</div>
      ${questions.map((question, index) => `
        <button type="button" class="suggestion-item" data-suggestion="${escapeHtml(question)}" ${isSending ? 'disabled' : ''}>
          <span class="suggestion-index">${String(index + 1).padStart(2, '0')}</span>
          <span class="suggestion-question">${escapeHtml(question)}</span>
          <span class="suggestion-arrow" aria-hidden="true">→</span>
        </button>`).join('')}
    </section>`;
  }

  function messageHtml(rawMessage) {
    const message = normalizeMessage(rawMessage);
    if (message.role === 'user') {
      return `<article class="message message-user"><div class="bubble">${escapeHtml(message.content)}</div></article>`;
    }
    if (message.type === 'retrieval') {
      const results = message.sources || [];
      const body = results.length ? `<div class="result-list">${results.map((source, index) => `
        <article class="result-item">
          <h3>${escapeHtml(source.docTitle)}</h3>
          <div class="result-path">${escapeHtml(source.headingPath || '未标注章节')} · 第 ${escapeHtml(source.ordinal)} 段 · 字符 ${source.start}–${source.end}</div>
          <p class="result-excerpt">${highlightText(source.excerpt, message.query || '')}</p>
          <div class="result-actions">
            <button type="button" class="text-button" data-source-index="${index}" data-message-id="${escapeHtml(message.id)}">查看原文</button>
            <button type="button" class="text-button" data-copy-source="${index}" data-message-id="${escapeHtml(message.id)}">复制片段</button>
          </div>
        </article>`).join('')}</div>`
        : `<div class="no-result"><strong>没有找到可靠片段。</strong><p>当前范围包含 ${state.selectedDocumentIds.length} 份资料。可以扩大范围，或换一个更具体的说法。</p></div>`;
      return `<article class="message" data-message-article="${escapeHtml(message.id)}">
        <div class="answer-meta"><strong>查原文</strong><span>${results.length} 个片段</span></div>${body}
        ${suggestionsHtml(message)}
      </article>`;
    }
    return `<article class="message" data-message-article="${escapeHtml(message.id)}">
      <div class="answer-meta"><strong>回答</strong><span>${message.sources?.length || 0} 个出处</span></div>
      <div class="answer-body">${renderAnswerText(message.answerText || '', message.id)}</div>
      <div class="answer-actions">
        <button type="button" data-copy-answer="${escapeHtml(message.id)}"><svg><use href="#i-copy"></use></svg>复制回答</button>
        <button type="button" data-regenerate="${escapeHtml(message.id)}">重新提问</button>
      </div>
      ${sourceListHtml(message)}
      ${suggestionsHtml(message)}
    </article>`;
  }

  function renderMessages(scrollToBottom = true) {
    const messages = state.activeConversation?.messages || [];
    elements.emptyState.hidden = messages.length > 0;
    elements.messageList.innerHTML = messages.map(messageHtml).join('');
    if (scrollToBottom) requestAnimationFrame(() => { elements.chatScroll.scrollTop = elements.chatScroll.scrollHeight; });
  }

  function findMessage(messageId) {
    const raw = state.activeConversation?.messages?.find((item) => String(item.id) === String(messageId));
    return raw ? normalizeMessage(raw) : null;
  }

  async function openSource(source, query = '') {
    if (!source) return;
    $('#sourceTitle').textContent = source.docTitle;
    $('#sourceMeta').textContent = `${source.headingPath || '未标注章节'} · 第 ${source.ordinal || '—'} 段 · 字符 ${source.start ?? 0}–${source.end ?? ''}`;
    $('#sourceBody').textContent = '正在加载原文…';
    elements.sourceDrawer.hidden = false;
    let content = source.docId ? state.documentContents.get(source.docId) : '';
    if (!content && source.docId) {
      try {
        const data = await api(`documents/${encodeURIComponent(source.docId)}`);
        content = data.document?.content || data.content || '';
        if (content) state.documentContents.set(source.docId, content);
      } catch (error) {
        showToast(error.message);
      }
    }
    content = content || source.text || source.excerpt || '';
    const chunkText = source.text || '';
    const index = chunkText ? content.indexOf(chunkText) : -1;
    $('#sourceBody').innerHTML = index >= 0
      ? `${escapeHtml(content.slice(0, index))}<mark id="sourceMark">${highlightText(chunkText, query)}</mark>${escapeHtml(content.slice(index + chunkText.length))}`
      : highlightText(content, query);
    requestAnimationFrame(() => $('#sourceMark')?.scrollIntoView({ block: 'center', behavior: 'smooth' }));
  }

  async function ensureConversation(query) {
    if (state.activeConversation?.id) return state.activeConversation;
    const data = await api('conversations', { method: 'POST', body: { title: query.slice(0, 28) } });
    const conversation = data.conversation || data;
    state.activeConversation = { ...conversation, messages: conversation.messages || [] };
    state.conversations.unshift({ ...conversation, messageCount: conversation.messageCount ?? 0 });
    renderConversations();
    return state.activeConversation;
  }

  function attachSuggestionsToLastAssistant(suggestions) {
    const questions = normalizeSuggestions(suggestions);
    if (!questions.length) return;
    const messages = state.activeConversation?.messages || [];
    for (let index = messages.length - 1; index >= 0; index -= 1) {
      if (messages[index].role === 'assistant') {
        if (!normalizeSuggestions(messages[index].suggestions).length) {
          messages[index] = { ...messages[index], suggestions: questions };
        }
        return;
      }
    }
  }

  function mergeConversationResponse(data, fallbackMessage = null) {
    const conversation = data?.conversation;
    const message = data?.message || fallbackMessage;
    if (conversation?.messages) {
      state.activeConversation = conversation;
    } else if (state.activeConversation) {
      if (conversation) Object.assign(state.activeConversation, conversation, { messages: state.activeConversation.messages });
      if (message && !state.activeConversation.messages.some((item) => String(item.id) === String(message.id))) {
        state.activeConversation.messages.push(message);
      }
    }
    if (conversation) {
      const summary = { ...conversation, messageCount: conversation.messageCount ?? state.activeConversation?.messages?.length ?? 0 };
      delete summary.messages;
      const index = state.conversations.findIndex((item) => item.id === summary.id);
      if (index >= 0) state.conversations[index] = { ...state.conversations[index], ...summary };
      else state.conversations.unshift(summary);
    }
    attachSuggestionsToLastAssistant(data?.suggestions || data?.message?.suggestions);
    renderConversations();
    renderMessages();
  }

  function setControlsEnabled() {
    elements.sendBtn.disabled = isSending;
    elements.questionInput.disabled = isSending;
    elements.sendBtn.firstChild.textContent = isSending ? '处理中' : '发送';
    $$('[data-suggestion]').forEach((button) => { button.disabled = isSending; });
  }

  async function submitQuestion(presetQuery = '') {
    const query = (presetQuery || elements.questionInput.value).trim();
    if (!query || isSending) return;
    if (state.mode === 'answer' && !modelConfigured()) {
      showToast('先配置自己的 API Key，或切换到“查原文”。');
      setView('settings');
      return;
    }
    if (!state.selectedDocumentIds.length) {
      showToast('当前范围为空，请先在书架勾选至少一份资料。');
      setView('library');
      return;
    }
    isSending = true;
    setControlsEnabled();
    let placeholderId = '';
    try {
      const conversation = await ensureConversation(query);
      conversation.messages ||= [];
      const tempUserId = `temp-user-${Date.now()}`;
      conversation.messages.push({ id: tempUserId, role: 'user', content: query, query, createdAt: new Date().toISOString() });
      if (!presetQuery) {
        elements.questionInput.value = '';
        autoResizeQuestion();
      }
      renderMessages();
      placeholderId = `pending-${Date.now()}`;
      elements.messageList.insertAdjacentHTML('beforeend', `
        <article class="message" id="${placeholderId}">
          <div class="answer-meta"><strong>${state.mode === 'answer' ? '回答' : '查原文'}</strong><span>处理中</span></div>
          <div class="typing-line"><i></i><span data-pending-text>正在书架里查找…</span></div>
          <div class="answer-body" data-stream-body></div>
          <div data-stream-sources></div>
        </article>`);
      elements.chatScroll.scrollTop = elements.chatScroll.scrollHeight;

      const body = {
        query,
        mode: state.mode === 'answer' ? 'agent' : 'retrieval',
        documentIds: [...state.selectedDocumentIds]
      };
      if (state.mode === 'retrieval') {
        const data = await api(`conversations/${encodeURIComponent(conversation.id)}/messages`, { method: 'POST', body });
        conversation.messages = conversation.messages.filter((item) => item.id !== tempUserId);
        if (!data.conversation?.messages) {
          conversation.messages.push({ id: `user-${Date.now()}`, role: 'user', content: query, query });
        }
        mergeConversationResponse(data);
      } else {
        await submitAnswerStream(conversation, query, body, placeholderId, tempUserId);
      }
      loadBootstrap().catch(() => {});
    } catch (error) {
      const placeholder = placeholderId ? document.getElementById(placeholderId) : null;
      if (placeholder) {
        placeholder.innerHTML = `<div class="no-result"><strong>这次没有完成。</strong><p>${escapeHtml(error.message || '请求失败。')}</p></div>`;
      }
      showToast(error.message || '请求失败');
      if (state.activeConversation?.id) {
        api(`conversations/${encodeURIComponent(state.activeConversation.id)}`).then((data) => {
          if (data.conversation?.messages) {
            state.activeConversation = data.conversation;
            renderMessages(false);
          }
        }).catch(() => {});
      }
    } finally {
      isSending = false;
      setControlsEnabled();
      elements.questionInput.focus();
    }
  }

  async function submitAnswerStream(conversation, query, body, placeholderId, tempUserId) {
    const response = await api(`conversations/${encodeURIComponent(conversation.id)}/messages`, {
      method: 'POST', body, raw: true, accept: 'text/event-stream'
    });
    if (!response.body) throw new Error('浏览器不支持流式响应。');
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let answerText = '';
    let sources = [];
    let suggestions = [];
    let finalData = null;
    let streamError = null;
    let renderQueued = false;

    const renderStream = () => {
      if (renderQueued) return;
      renderQueued = true;
      requestAnimationFrame(() => {
        renderQueued = false;
        const article = document.getElementById(placeholderId);
        if (!article) return;
        const pending = article.querySelector('[data-pending-text]');
        if (pending && answerText) pending.textContent = '正在写回答…';
        const bodyElement = article.querySelector('[data-stream-body]');
        if (bodyElement) {
          bodyElement.innerHTML = renderAnswerText(answerText, placeholderId);
          bodyElement.classList.toggle('streaming-cursor', Boolean(answerText));
        }
        const sourcesElement = article.querySelector('[data-stream-sources]');
        if (sourcesElement && sources.length) {
          sourcesElement.innerHTML = sourceListHtml(normalizeMessage({
            id: placeholderId, role: 'assistant', type: 'answer', query, sources
          }));
        }
        elements.chatScroll.scrollTop = elements.chatScroll.scrollHeight;
      });
    };

    const handleEvent = (event, data) => {
      const eventType = data?.type || event;
      if (eventType === 'suggestions') {
        suggestions = normalizeSuggestions(data.questions || data.suggestions);
      } else if (event === 'meta') {
        const pending = document.getElementById(placeholderId)?.querySelector('[data-pending-text]');
        if (pending) pending.textContent = data.message || '正在书架里查找…';
      } else if (event === 'sources') {
        sources = (data.sources || data.citations || []).map(normalizeSource);
        renderStream();
      } else if (event === 'delta') {
        answerText += data.text || data.delta || data.content || '';
        renderStream();
      } else if (event === 'done' || eventType === 'done') {
        finalData = data;
        const doneSuggestions = normalizeSuggestions(data.suggestions || data.message?.suggestions);
        if (doneSuggestions.length) suggestions = doneSuggestions;
      } else if (event === 'error') {
        const status = data.status || data.statusCode;
        streamError = new Error(data.message || data.detail || '回答没有完成。');
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
      let boundary;
      while ((boundary = buffer.indexOf('\n\n')) >= 0) {
        const block = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        let event = 'message';
        const dataLines = [];
        for (const line of block.split(/\r?\n/)) {
          if (line.startsWith('event:')) event = line.slice(6).trim();
          else if (line.startsWith('data:')) dataLines.push(line.slice(5).trimStart());
        }
        if (!dataLines.length) continue;
        const raw = dataLines.join('\n');
        if (raw === '[DONE]') continue;
        try { handleEvent(event, JSON.parse(raw)); } catch { handleEvent(event, { text: raw }); }
      }
      if (done) break;
    }
    if (streamError) throw streamError;
    conversation.messages = conversation.messages.filter((item) => item.id !== tempUserId);
    if (finalData && suggestions.length && !normalizeSuggestions(finalData.suggestions).length) {
      finalData = { ...finalData, suggestions };
    }
    if (finalData?.conversation?.messages) {
      mergeConversationResponse(finalData);
    } else if (finalData?.message) {
      conversation.messages.push({ id: `user-${Date.now()}`, role: 'user', content: query, query });
      mergeConversationResponse(finalData);
    } else {
      const data = await api(`conversations/${encodeURIComponent(conversation.id)}`);
      if (data.conversation?.messages) mergeConversationResponse(suggestions.length ? { ...data, suggestions } : data);
      else {
        conversation.messages.push({ id: `user-${Date.now()}`, role: 'user', content: query, query });
        conversation.messages.push({
          id: `assistant-${Date.now()}`, role: 'assistant', type: 'answer', query, answerText, sources, suggestions
        });
        renderMessages();
      }
    }
  }

  function autoResizeQuestion() {
    elements.questionInput.style.height = 'auto';
    elements.questionInput.style.height = `${Math.min(180, Math.max(72, elements.questionInput.scrollHeight))}px`;
  }

  /* ---------- 导入 ---------- */
  function queueItemElement(title, detail) {
    const queue = $('#importQueue');
    if (queue.querySelector('.muted')) queue.innerHTML = '';
    const item = document.createElement('div');
    item.className = 'queue-item';
    item.innerHTML = `<span><strong>${escapeHtml(title)}</strong><small data-queue-detail>${escapeHtml(detail)}</small></span>
      <span class="queue-progress"><i style="width:4%"></i></span>
      <span class="queue-state" data-queue-state>排队中</span>`;
    queue.prepend(item);
    return item;
  }

  function updateQueueItem(item, job, documentRecord) {
    if (!item) return;
    const progress = clamp(Number(job?.progress) || 0, 0, 100);
    item.querySelector('.queue-progress i').style.width = `${Math.max(4, progress)}%`;
    const stateElement = item.querySelector('[data-queue-state]');
    const detailElement = item.querySelector('[data-queue-detail]');
    const [label] = statusInfo(job?.status || documentRecord?.status);
    stateElement.textContent = label;
    stateElement.classList.toggle('is-error', ['failed', 'error'].includes(job?.status));
    if (job?.error || documentRecord?.error) detailElement.textContent = job?.error || documentRecord.error;
    else if (documentRecord) detailElement.textContent = `${formatNumber(documentRecord.charCount || 0)} 字符`;
  }

  async function pollJob(jobId, onUpdate = null) {
    if (!jobId) return null;
    const started = Date.now();
    while (Date.now() - started < 10 * 60 * 1000) {
      const data = await api(`jobs/${encodeURIComponent(jobId)}`);
      const job = data.job || data;
      onUpdate?.(job);
      if (['ready', 'completed', 'succeeded', 'failed', 'error', 'cancelled'].includes(job.status)) return job;
      await sleep(850);
    }
    throw new Error('处理等待超时，请稍后刷新书架。');
  }

  async function finishImport(documentRecord, job, queueItem) {
    updateQueueItem(queueItem, job, documentRecord);
    if (job?.id && !['ready', 'completed', 'succeeded', 'failed', 'error'].includes(job.status)) {
      job = await pollJob(job.id, (nextJob) => updateQueueItem(queueItem, nextJob, documentRecord));
    }
    await loadBootstrap();
    const refreshed = state.documents.find((doc) => doc.id === documentRecord?.id) || documentRecord;
    if (refreshed?.id && !state.selectedDocumentIds.includes(refreshed.id)) {
      state.selectedDocumentIds.push(refreshed.id);
      renderLibrary();
      saveScope();
    }
    updateQueueItem(queueItem, job || {
      status: refreshed?.status,
      progress: refreshed?.status === 'ready' ? 100 : 0,
      error: refreshed?.error
    }, refreshed);
    if (['failed', 'error'].includes(job?.status) || ['failed', 'error'].includes(refreshed?.status)) {
      showToast(`《${refreshed?.title || '资料'}》处理失败。`);
    } else {
      showToast(`《${refreshed?.title || '资料'}》已上架。`);
    }
  }

  async function importFiles(files) {
    if (!state.kb?.id) {
      showToast('书架尚未准备好，请稍后重试。');
      return;
    }
    for (const file of files) {
      const queueItem = queueItemElement(file.name, `${formatNumber(file.size)} 字节`);
      if (file.size > 64 * 1024 * 1024) {
        updateQueueItem(queueItem, { status: 'failed', progress: 100, error: '文件超过 64 MB，暂时无法导入。' }, null);
        continue;
      }
      try {
        const form = new FormData();
        form.append('file', file);
        const data = await api(`knowledge-bases/${encodeURIComponent(state.kb.id)}/documents`, { method: 'POST', body: form });
        await finishImport(data.document || data, data.job, queueItem);
      } catch (error) {
        updateQueueItem(queueItem, { status: 'failed', progress: 100, error: error.message }, null);
        showToast(error.message);
      }
    }
  }

  async function importPastedText() {
    const title = $('#pasteTitle').value.trim();
    const content = $('#pasteContent').value.trim();
    if (!title || !content) {
      showToast('请填写标题和正文。');
      return;
    }
    const queueItem = queueItemElement(title, `${formatNumber(content.length)} 字符`);
    const button = $('#pasteImportBtn');
    button.disabled = true;
    try {
      const data = await api(`knowledge-bases/${encodeURIComponent(state.kb.id)}/documents/text`, {
        method: 'POST', body: { title, content }
      });
      await finishImport(data.document || data, data.job, queueItem);
      $('#pasteTitle').value = '';
      $('#pasteContent').value = '';
    } catch (error) {
      updateQueueItem(queueItem, { status: 'failed', progress: 100, error: error.message }, null);
      showToast(error.message);
    } finally {
      button.disabled = false;
    }
  }

  /* ---------- 事件 ---------- */
  function bindEvents() {
    document.addEventListener('click', async (event) => {
      const homeButton = event.target.closest('[data-home]');
      if (homeButton) {
        event.preventDefault();
        setView('ask');
        elements.questionInput.focus();
        return;
      }
      const viewButton = event.target.closest('[data-view]');
      if (viewButton) { setView(viewButton.dataset.view); return; }
      const starter = event.target.closest('[data-starter]');
      if (starter) { submitQuestion(starter.dataset.starter); return; }
      const suggestion = event.target.closest('[data-suggestion]');
      if (suggestion) {
        if (!suggestion.disabled && !isSending) submitQuestion(suggestion.dataset.suggestion);
        return;
      }

      const citation = event.target.closest('[data-citation]');
      if (citation) {
        const message = findMessage(citation.dataset.messageId);
        const source = message?.sources[Number(citation.dataset.citation) - 1];
        if (source) openSource(source, message.query);
        return;
      }
      const sourceButton = event.target.closest('[data-source-index]');
      if (sourceButton) {
        const message = findMessage(sourceButton.dataset.messageId);
        const source = message?.sources[Number(sourceButton.dataset.sourceIndex)];
        if (source) openSource(source, message.query);
        return;
      }
      const copyAnswer = event.target.closest('[data-copy-answer]');
      if (copyAnswer) {
        const message = findMessage(copyAnswer.dataset.copyAnswer);
        if (message) {
          await navigator.clipboard.writeText(message.answerText || '').catch(() => {});
          showToast('回答已复制。');
        }
        return;
      }
      const copySource = event.target.closest('[data-copy-source]');
      if (copySource) {
        const message = findMessage(copySource.dataset.messageId);
        const selected = message?.sources[Number(copySource.getAttribute('data-copy-source'))];
        if (selected) {
          await navigator.clipboard.writeText(selected.excerpt || selected.text || '').catch(() => {});
          showToast('片段已复制。');
        }
        return;
      }
      const regenerate = event.target.closest('[data-regenerate]');
      if (regenerate) {
        const message = findMessage(regenerate.dataset.regenerate);
        if (message?.query) submitQuestion(message.query);
        return;
      }
      const preview = event.target.closest('[data-preview-doc]');
      if (preview) {
        const doc = state.documents.find((item) => item.id === preview.dataset.previewDoc);
        if (doc) {
          openSource(normalizeSource({
            docId: doc.id,
            docTitle: doc.title,
            headingPath: '全文',
            ordinal: '—',
            start: 0,
            end: doc.charCount || '',
            text: '',
            excerpt: doc.previewText || ''
          }));
        }
        return;
      }
      const remove = event.target.closest('[data-delete-doc]');
      if (remove) {
        const doc = state.documents.find((item) => item.id === remove.dataset.deleteDoc);
        if (!doc || !window.confirm(`删除《${doc.title}》？删除后不能恢复。`)) return;
        try {
          await api(`documents/${encodeURIComponent(doc.id)}`, { method: 'DELETE' });
          state.selectedDocumentIds = state.selectedDocumentIds.filter((id) => id !== doc.id);
          state.documentContents.delete(doc.id);
          saveScope();
          await loadBootstrap();
          showToast('资料已删除。');
        } catch (error) {
          showToast(error.message);
        }
        return;
      }
      const deleteConversation = event.target.closest('[data-delete-conversation]');
      if (deleteConversation) {
        event.stopPropagation();
        const id = deleteConversation.dataset.deleteConversation;
        try {
          await api(`conversations/${encodeURIComponent(id)}`, { method: 'DELETE' });
          state.conversations = state.conversations.filter((item) => item.id !== id);
          if (state.activeConversation?.id === id) state.activeConversation = null;
          renderConversations();
          renderMessages(false);
        } catch (error) {
          showToast(error.message);
        }
        return;
      }
      const conversationItem = event.target.closest('[data-conversation-id]');
      if (conversationItem) {
        try {
          const data = await api(`conversations/${encodeURIComponent(conversationItem.dataset.conversationId)}`);
          state.activeConversation = data.conversation || data;
          renderConversations();
          renderMessages();
          setView('ask', false);
        } catch (error) {
          showToast(error.message);
        }
      }
    });

    document.addEventListener('change', (event) => {
      const checkbox = event.target.closest('[data-select-doc]');
      if (!checkbox) return;
      const id = checkbox.dataset.selectDoc;
      state.selectedDocumentIds = checkbox.checked
        ? [...new Set([...state.selectedDocumentIds, id])]
        : state.selectedDocumentIds.filter((item) => item !== id);
      saveScope();
      renderLibrary();
    });

    $('#modelConfigForm').addEventListener('submit', (event) => {
      event.preventDefault();
      saveModelConfig(false);
    });
    $('#testModelBtn').addEventListener('click', testModelConfig);
    $('#clearKeyBtn').addEventListener('click', () => {
      if (window.confirm('清除本机保存的 API Key？清除后仍可查原文，但不能生成回答和导图。')) saveModelConfig(true);
    });
    $('#sourceClose').addEventListener('click', () => { elements.sourceDrawer.hidden = true; });
    document.addEventListener('keydown', (event) => {
      if (event.key === 'Escape') {
        elements.sourceDrawer.hidden = true;
      }
      const item = event.target.closest?.('[data-conversation-id]');
      if (item && (event.key === 'Enter' || event.key === ' ')) {
        event.preventDefault();
        item.click();
      }
    });

    $$('[data-mode]').forEach((button) => {
      button.addEventListener('click', () => {
        state.mode = button.dataset.mode;
        $$('[data-mode]').forEach((item) => item.setAttribute('aria-selected', String(item === button)));
        elements.questionInput.placeholder = state.mode === 'answer'
          ? '写下问题。回答只依据当前选中的资料。'
          : '写下关键词或问题，直接查看原文片段。';
        elements.questionInput.focus();
      });
    });
    $('#scopeButton').addEventListener('click', () => setView('library'));
    $('#composer').addEventListener('submit', (event) => {
      event.preventDefault();
      submitQuestion();
    });
    elements.questionInput.addEventListener('input', autoResizeQuestion);
    elements.questionInput.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        submitQuestion();
      }
    });
    $('#newConversationBtn').addEventListener('click', () => {
      state.activeConversation = null;
      renderConversations();
      renderMessages(false);
      elements.questionInput.focus();
    });

    $('#docSearch').addEventListener('input', renderLibrary);
    $('#selectAllDocs').addEventListener('click', () => {
      state.selectedDocumentIds = state.documents.map((doc) => doc.id);
      saveScope();
      renderLibrary();
    });
    $('#clearDocs').addEventListener('click', () => {
      state.selectedDocumentIds = [];
      saveScope();
      renderLibrary();
    });

    const dropZone = $('#dropZone');
    const fileInput = $('#fileInput');
    fileInput.addEventListener('change', () => {
      importFiles([...fileInput.files]);
      fileInput.value = '';
    });
    ['dragenter', 'dragover'].forEach((name) => dropZone.addEventListener(name, (event) => {
      event.preventDefault();
      dropZone.classList.add('is-dragging');
    }));
    ['dragleave', 'drop'].forEach((name) => dropZone.addEventListener(name, (event) => {
      event.preventDefault();
      dropZone.classList.remove('is-dragging');
    }));
    dropZone.addEventListener('drop', (event) => importFiles([...event.dataTransfer.files]));
    $('#pasteImportBtn').addEventListener('click', importPastedText);
    bindMindMapEvents();
  }

  async function init() {
    bindEvents();
    autoResizeQuestion();
    renderAll();
    try {
      await loadBootstrap();
      if (state.conversations.length && !state.activeConversation) {
        const data = await api(`conversations/${encodeURIComponent(state.conversations[0].id)}`).catch(() => null);
        if (data?.conversation) {
          state.activeConversation = data.conversation;
          renderConversations();
          renderMessages(false);
        }
      }
    } catch (error) {
      showToast(error.message || '本地服务读取失败，请确认后端已启动。');
    }
  }

  init();
})();
