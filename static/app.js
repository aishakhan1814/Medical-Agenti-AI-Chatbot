
const landingView = document.getElementById("landingView");
const chatWorkspace = document.getElementById("chatWorkspace");
const navStatus = document.getElementById("navStatus");
const navStatusText = document.getElementById("navStatusText");
const mobileNavToggle = document.getElementById("mobileNavToggle");
const mobileNavDrawer = document.getElementById("mobileNavDrawer");
const backToHomeBtn = document.getElementById("backToHomeBtn");
const topbarHomeBtn = document.getElementById("topbarHomeBtn");

const messageInput = document.getElementById("messageInput");
const sendBtn = document.getElementById("sendBtn");
const messagesContainer = document.getElementById("messagesContainer");
const welcomeScreen = document.getElementById("welcomeScreen");
const chatArea = document.getElementById("chatArea");

const connectionStatus = document.getElementById("connectionStatus");
const statusText = document.getElementById("statusText");
const newChatBtn = document.getElementById("newChatBtn");
const historyList = document.getElementById("historyList");
const menuBtn = document.getElementById("menuBtn");
const sidebar = document.getElementById("sidebar");

const uploadBtn = document.getElementById("uploadBtn");
const imageInput = document.getElementById("imageInput");
const imagePreviewStrip = document.getElementById("imagePreviewStrip");
const imagePreviewThumb = document.getElementById("imagePreviewThumb");
const imagePreviewName = document.getElementById("imagePreviewName");
const removeImageBtn = document.getElementById("removeImageBtn");
const inputFeedback = document.getElementById("inputFeedback");

const cameraBtn = document.getElementById("cameraBtn");
const cameraModal = document.getElementById("cameraModal");
const closeCameraBtn = document.getElementById("closeCameraBtn");
const cameraVideo = document.getElementById("cameraVideo");
const cameraCapturedPreview = document.getElementById("cameraCapturedPreview");
const cameraCanvas = document.getElementById("cameraCanvas");
const cameraError = document.getElementById("cameraError");
const capturePhotoBtn = document.getElementById("capturePhotoBtn");
const retakePhotoBtn = document.getElementById("retakePhotoBtn");
const usePhotoBtn = document.getElementById("usePhotoBtn");

const micBtn = document.getElementById("micBtn");

let conversationHistory = [];
let isSending = false;
let selectedImageData = null;
let selectedImageLabel = "";

let cameraStream = null;
let capturedCameraData = null;

let recognition = null;
let isRecording = false;
let voiceBaseText = "";
let voiceFinalTranscript = "";

let activeSpeechBtn = null;
let activeStopBtn = null;
let isSpeechPaused = false;
let activeUtteranceId = 0;

const ACTIVE_CONV_KEY = "medicare_active_conversation_id";

function createConversationId() {
    return window.crypto && window.crypto.randomUUID
        ? window.crypto.randomUUID()
        : "conversation-" + Date.now();
}

let conversationId = null;
let loadToken = 0;

function setActiveConversationId(id) {
    conversationId = id || null;
    if (conversationId) {
        localStorage.setItem(ACTIVE_CONV_KEY, conversationId);
        const url = new URL(window.location.href);
        url.searchParams.set("c", conversationId);
        url.searchParams.delete("q");
        window.history.replaceState({}, "", url.toString());
    } else {
        localStorage.removeItem(ACTIVE_CONV_KEY);
        const url = new URL(window.location.href);
        url.searchParams.delete("c");
        url.searchParams.delete("q");
        window.history.replaceState({}, "", url.toString());
    }
    highlightActiveConversation();
}

function highlightActiveConversation() {
    if (!historyList) return;
    historyList.querySelectorAll(".history-item").forEach(el => {
        el.classList.toggle("active", el.dataset.id === conversationId);
    });
}

function renderConversationList(conversations) {
    if (!historyList) return;
    historyList.innerHTML = "";

    if (!Array.isArray(conversations) || conversations.length === 0) {
        const empty = document.createElement("p");
        empty.className = "history-empty";
        empty.textContent = "No saved conversations yet.";
        historyList.appendChild(empty);
        return;
    }

    conversations.forEach(conv => {
        const item = document.createElement("div");
        item.className = "history-item";
        item.dataset.id = conv.id;
        if (conv.id === conversationId) {
            item.classList.add("active");
        }

        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "history-item-btn";
        btn.textContent = conv.title || "New Chat";
        btn.title = conv.title || "New Chat";
        btn.addEventListener("click", () => {
            if (!isSending) {
                loadConversation(conv.id);
            }
        });

        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "history-delete-btn";
        delBtn.textContent = "✕";
        delBtn.title = "Delete conversation";
        delBtn.setAttribute("aria-label", `Delete ${conv.title || "conversation"}`);
        delBtn.addEventListener("click", async event => {
            event.stopPropagation();
            if (isSending) return;
            await deleteConversationById(conv.id);
        });

        item.appendChild(btn);
        item.appendChild(delBtn);
        historyList.appendChild(item);
    });
}

async function refreshConversationList() {
    try {
        const resp = await fetch("/api/conversations");
        if (!resp.ok) return [];
        const data = await resp.json();
        const convs = data.conversations || [];
        renderConversationList(convs);
        return convs;
    } catch (_) {
        return [];
    }
}

async function loadConversation(id) {
    const myToken = ++loadToken;
    stopAllSpeech();
    clearSelectedImage();
    clearFeedback();

    try {
        const resp = await fetch(`/api/conversations/${encodeURIComponent(id)}`);
        if (!resp.ok) {
            return false;
        }
        const data = await resp.json();
        if (myToken !== loadToken) {
            return false;
        }

        setActiveConversationId(data.conversation.id);
        messagesContainer.innerHTML = "";
        conversationHistory = [];

        const msgs = data.messages || [];
        if (msgs.length === 0) {
            welcomeScreen.style.display = "block";
            chatArea.scrollTop = 0;
        } else {
            welcomeScreen.style.display = "none";
            msgs.forEach(msg => {
                const displayContent = msg.has_image && msg.role === "user"
                    ? `[Image attached] ${msg.content}`
                    : msg.content;
                addMessage(msg.role, displayContent, msg.sources || []);
                conversationHistory.push({
                    role: msg.role,
                    content: msg.content
                });
            });
        }

        sidebar.classList.remove("open");
        messageInput.focus();
        return true;
    } catch (err) {
        console.error("Failed to load conversation:", err);
        return false;
    }
}

async function createNewConversationSession() {
    stopAllSpeech();
    clearSelectedImage();
    clearFeedback();
    loadToken += 1;

    conversationHistory = [];
    messagesContainer.innerHTML = "";
    welcomeScreen.style.display = "block";
    chatArea.scrollTop = 0;
    messageInput.value = "";
    messageInput.style.height = "34px";

    try {
        const resp = await fetch("/api/conversations", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ title: "New Chat" })
        });
        if (resp.ok) {
            const data = await resp.json();
            setActiveConversationId(data.conversation.id);
            await refreshConversationList();
        } else {
            setActiveConversationId(createConversationId());
        }
    } catch (_) {
        setActiveConversationId(createConversationId());
    }

    messageInput.focus();
    sidebar.classList.remove("open");
}

async function deleteConversationById(id) {
    try {
        const resp = await fetch(`/api/conversations/${encodeURIComponent(id)}`, {
            method: "DELETE"
        });
        if (!resp.ok) return;

        const remaining = await refreshConversationList();
        if (id === conversationId) {
            if (remaining.length > 0) {
                await loadConversation(remaining[0].id);
            } else {
                setActiveConversationId(null);
                conversationHistory = [];
                messagesContainer.innerHTML = "";
                welcomeScreen.style.display = "block";
            }
        }
    } catch (err) {
        console.error("Delete conversation error:", err);
    }
}

function showFeedback(message, isError = false) {
    inputFeedback.textContent = message;
    inputFeedback.classList.toggle("error", isError);
    inputFeedback.hidden = false;
}

function clearFeedback() {
    inputFeedback.textContent = "";
    inputFeedback.classList.remove("error");
    inputFeedback.hidden = true;
}

function resizeMessageInput() {
    messageInput.style.height = "34px";
    messageInput.style.height = Math.min(messageInput.scrollHeight, 130) + "px";
}

// Check whether the backend is running
async function checkConnection() {
    try {
        const response = await fetch("/api/health");

        if (!response.ok) {
            throw new Error("Backend unavailable");
        }

        connectionStatus.className = "connection-status connected";
        statusText.textContent = "System online";
        if (navStatus && navStatusText) {
            navStatus.className = "nav-status connected";
            navStatusText.textContent = "System online";
        }

    } catch (error) {
        connectionStatus.className = "connection-status disconnected";
        statusText.textContent = "System offline";
        if (navStatus && navStatusText) {
            navStatus.className = "nav-status disconnected";
            navStatusText.textContent = "System offline";
        }
    }
}

function openChatWorkspace(prefillQuestion = "") {
    if (landingView) {
        landingView.hidden = true;
    }
    if (chatWorkspace) {
        chatWorkspace.hidden = false;
    }
    if (mobileNavDrawer) {
        mobileNavDrawer.hidden = true;
        mobileNavToggle?.setAttribute("aria-expanded", "false");
    }
    if (prefillQuestion) {
        sendMessage(prefillQuestion);
        return;
    }
    messageInput.focus();
}

function openLandingView() {
    stopAllSpeech();
    if (chatWorkspace) {
        chatWorkspace.hidden = true;
    }
    if (landingView) {
        landingView.hidden = false;
    }
    sidebar.classList.remove("open");
    window.scrollTo({ top: 0, behavior: "smooth" });
}

document.querySelectorAll("[data-open-chat]").forEach(btn => {
    btn.addEventListener("click", () => {
        const prefill = btn.dataset.prefill || "";
        openChatWorkspace(prefill);
    });
});

if (backToHomeBtn) {
    backToHomeBtn.addEventListener("click", openLandingView);
}
if (topbarHomeBtn) {
    topbarHomeBtn.addEventListener("click", openLandingView);
}

if (mobileNavToggle && mobileNavDrawer) {
    mobileNavToggle.addEventListener("click", () => {
        const nextHidden = !mobileNavDrawer.hidden;
        mobileNavDrawer.hidden = nextHidden;
        mobileNavToggle.setAttribute("aria-expanded", String(!nextHidden));
    });

    mobileNavDrawer.querySelectorAll("a").forEach(link => {
        link.addEventListener("click", () => {
            mobileNavDrawer.hidden = true;
            mobileNavToggle.setAttribute("aria-expanded", "false");
        });
    });
}

// Create a chat message
function addMessage(role, text, sources = [], imageUrl = null) {
    const message = document.createElement("div");
    message.className = `message ${role}`;

    if (role === "assistant") {
        const avatar = document.createElement("div");
        avatar.className = "message-avatar";
        avatar.textContent = "✚";
        message.appendChild(avatar);
    }

    const content = document.createElement("div");
    content.className = "message-content";

    if (role === "user" && imageUrl) {
        const img = document.createElement("img");
        img.src = imageUrl;
        img.alt = "Attached medical image";
        img.className = "user-message-image";
        content.appendChild(img);
    }

    const messageText = document.createElement("div");
    messageText.className = "message-text";
    messageText.textContent = text;

    content.appendChild(messageText);

    if (role === "assistant") {
        const meta = document.createElement("div");
        meta.className = "message-meta";

        const label = document.createElement("span");
        label.textContent = "MediCare AI";
        meta.appendChild(label);

        const ttsControls = createTtsControls(text);
        if (ttsControls) {
            meta.appendChild(ttsControls);
        }

        content.appendChild(meta);

        if (Array.isArray(sources) && sources.length > 0) {
            const sourceList = document.createElement("div");
            sourceList.className = "source-list";

            const title = document.createElement("div");
            title.className = "source-title";
            title.textContent = "SOURCES USED";
            sourceList.appendChild(title);

            sources.forEach(source => {
                const item = document.createElement("span");
                item.className = "source-item";

                if (typeof source === "string") {
                    item.textContent = source;
                } else if (source.url) {
                    const link = document.createElement("a");
                    link.href = source.url;
                    link.target = "_blank";
                    link.rel = "noopener noreferrer";
                    link.textContent = source.title || source.url;
                    item.appendChild(link);
                } else if (source.page) {
                    const name = source.source || "Medical_book.pdf";
                    item.textContent = `${name} · p.${source.page}`;
                } else {
                    item.textContent =
                        source.title ||
                        source.source ||
                        "Reference";
                }

                sourceList.appendChild(item);
            });

            content.appendChild(sourceList);
        }
    }

    if (role === "user") {
        const meta = document.createElement("div");
        meta.className = "message-meta";
        meta.textContent = "You";
        content.appendChild(meta);
    }

    message.appendChild(content);
    messagesContainer.appendChild(message);

    scrollToBottom();
    return message;
}

// Add animated loading indicator
function showTypingIndicator() {
    const message = document.createElement("div");
    message.className = "message assistant";
    message.id = "typingIndicator";

    const avatar = document.createElement("div");
    avatar.className = "message-avatar";
    avatar.textContent = "✚";

    const content = document.createElement("div");
    content.className = "message-content";

    const indicator = document.createElement("div");
    indicator.className = "typing-indicator";

    for (let i = 0; i < 3; i++) {
        const dot = document.createElement("span");
        indicator.appendChild(dot);
    }

    content.appendChild(indicator);
    message.appendChild(avatar);
    message.appendChild(content);

    messagesContainer.appendChild(message);
    scrollToBottom();
}

// Remove loading indicator
function removeTypingIndicator() {
    const indicator = document.getElementById("typingIndicator");

    if (indicator) {
        indicator.remove();
    }
}

// Scroll chat to latest message
function scrollToBottom() {
    requestAnimationFrame(() => {
        chatArea.scrollTop = chatArea.scrollHeight;
    });
}

// Send message to FastAPI
async function sendMessage(text) {
    const question = text.trim();
    const attachedImage = selectedImageData;

    if ((!question && !attachedImage) || isSending) {
        return;
    }

    if (isRecording && recognition) {
        recognition.stop();
    }

    clearFeedback();
    isSending = true;
    sendBtn.disabled = true;

    if (!conversationId) {
        try {
            const createResp = await fetch("/api/conversations", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ title: "New Chat" })
            });
            if (createResp.ok) {
                const created = await createResp.json();
                setActiveConversationId(created.conversation.id);
            } else {
                setActiveConversationId(createConversationId());
            }
        } catch (_) {
            setActiveConversationId(createConversationId());
        }
    }

    const requestConversationId = conversationId;
    welcomeScreen.style.display = "none";

    const displayQuestion = question || "Attached image for observation";
    addMessage("user", displayQuestion, [], attachedImage);

    conversationHistory.push({
        role: "user",
        content: displayQuestion
    });

    messageInput.value = "";
    messageInput.style.height = "34px";
    clearSelectedImage();

    showTypingIndicator();

    try {
        const response = await fetch("/api/chat", {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
                "X-Conversation-ID": requestConversationId
            },
            body: JSON.stringify({
                message: question,
                history: conversationHistory.slice(0, -1),
                image_data: attachedImage,
                conversation_id: requestConversationId
            })
        });

        if (!response.ok) {
            let errorMessage = "The server could not process your question.";

            try {
                const errorData = await response.json();
                errorMessage =
                    errorData.detail ||
                    errorData.message ||
                    errorMessage;
            } catch (_) {}

            throw new Error(errorMessage);
        }

        const data = await response.json();

        const answer =
            data.answer ||
            data.response ||
            data.message ||
            "I couldn't generate a response. Please try again.";

        const sources = data.sources || [];

        removeTypingIndicator();

        if (data.conversation_id && data.conversation_id !== conversationId) {
            setActiveConversationId(data.conversation_id);
        }

        addMessage("assistant", answer, sources);

        conversationHistory.push({
            role: "assistant",
            content: answer
        });

        await refreshConversationList();

    } catch (error) {
        removeTypingIndicator();

        addMessage(
            "assistant",
            "I'm sorry, I couldn't connect to the medical AI backend.\n\n" +
            "Please check that your FastAPI server and Ollama are running.\n\n" +
            "Error: " + error.message
        );

        console.error("Chat error:", error);

    } finally {
        isSending = false;
        sendBtn.disabled = false;
        messageInput.focus();
    }
}

// --- IMAGE UPLOAD ---
function setSelectedImage(dataUrl, label) {
    selectedImageData = dataUrl;
    selectedImageLabel = label || "Selected image";
    imagePreviewThumb.src = dataUrl;
    imagePreviewName.textContent = selectedImageLabel;
    imagePreviewStrip.hidden = false;
}

function clearSelectedImage() {
    selectedImageData = null;
    selectedImageLabel = "";
    imagePreviewThumb.removeAttribute("src");
    imagePreviewName.textContent = "Selected image";
    imagePreviewStrip.hidden = true;
    imageInput.value = "";
}

function handleImageFile(file) {
    if (!file) {
        return;
    }

    const allowed = ["image/jpeg", "image/png", "image/webp"];
    if (!allowed.includes(file.type)) {
        showFeedback("Please select a JPEG, PNG, or WebP image.", true);
        imageInput.value = "";
        return;
    }

    if (file.size > 5_000_000) {
        showFeedback("Image is too large. Maximum allowed size is 5 MB.", true);
        imageInput.value = "";
        return;
    }

    clearFeedback();
    const reader = new FileReader();
    reader.onload = () => {
        setSelectedImage(reader.result, file.name);
        messageInput.focus();
    };
    reader.onerror = () => {
        showFeedback("Could not read the selected image file.", true);
    };
    reader.readAsDataURL(file);
}

uploadBtn.addEventListener("click", () => {
    imageInput.click();
});

imageInput.addEventListener("change", event => {
    handleImageFile(event.target.files[0]);
});

removeImageBtn.addEventListener("click", () => {
    clearSelectedImage();
});

// --- CAMERA CAPTURE ---
function stopCameraStream() {
    if (cameraStream) {
        cameraStream.getTracks().forEach(track => track.stop());
        cameraStream = null;
    }
    cameraVideo.srcObject = null;
}

function resetCameraModalUi() {
    capturedCameraData = null;
    cameraError.hidden = true;
    cameraError.textContent = "";
    cameraVideo.hidden = false;
    cameraCapturedPreview.hidden = true;
    cameraCapturedPreview.removeAttribute("src");
    capturePhotoBtn.hidden = false;
    capturePhotoBtn.disabled = false;
    retakePhotoBtn.hidden = true;
    usePhotoBtn.hidden = true;
}

function closeCameraModal() {
    stopCameraStream();
    cameraModal.hidden = true;
    resetCameraModalUi();
}

async function openCameraModal() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        showFeedback("Camera capture is not supported in this browser or context.", true);
        return;
    }

    clearFeedback();
    resetCameraModalUi();
    cameraModal.hidden = false;

    try {
        try {
            cameraStream = await navigator.mediaDevices.getUserMedia({
                video: { facingMode: "environment" }
            });
        } catch (_) {
            cameraStream = await navigator.mediaDevices.getUserMedia({ video: true });
        }
        cameraVideo.srcObject = cameraStream;
    } catch (err) {
        capturePhotoBtn.disabled = true;
        cameraError.hidden = false;
        if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
            cameraError.textContent = "Camera permission was denied. Please allow camera access in your browser settings.";
        } else if (err.name === "NotFoundError" || err.name === "DevicesNotFoundError") {
            cameraError.textContent = "No camera device was found on this computer.";
        } else {
            cameraError.textContent = "Could not access camera: " + (err.message || err.name);
        }
    }
}

cameraBtn.addEventListener("click", openCameraModal);
closeCameraBtn.addEventListener("click", closeCameraModal);

cameraModal.addEventListener("click", event => {
    if (event.target === cameraModal) {
        closeCameraModal();
    }
});

capturePhotoBtn.addEventListener("click", () => {
    if (!cameraStream || !cameraVideo.videoWidth) {
        cameraError.hidden = false;
        cameraError.textContent = "Camera feed is not ready yet. Please try again.";
        return;
    }

    cameraCanvas.width = cameraVideo.videoWidth;
    cameraCanvas.height = cameraVideo.videoHeight;
    const ctx = cameraCanvas.getContext("2d");
    ctx.drawImage(cameraVideo, 0, 0);

    capturedCameraData = cameraCanvas.toDataURL("image/jpeg", 0.85);
    cameraCapturedPreview.src = capturedCameraData;
    cameraVideo.hidden = true;
    cameraCapturedPreview.hidden = false;
    capturePhotoBtn.hidden = true;
    retakePhotoBtn.hidden = false;
    usePhotoBtn.hidden = false;
});

retakePhotoBtn.addEventListener("click", () => {
    capturedCameraData = null;
    cameraCapturedPreview.hidden = true;
    cameraVideo.hidden = false;
    capturePhotoBtn.hidden = false;
    retakePhotoBtn.hidden = true;
    usePhotoBtn.hidden = true;
});

usePhotoBtn.addEventListener("click", () => {
    if (capturedCameraData) {
        setSelectedImage(capturedCameraData, "Camera photo.jpg");
    }
    closeCameraModal();
    messageInput.focus();
});

// --- VOICE TO TEXT (Web Speech API) ---
function stopVoiceRecognition() {
    isRecording = false;
    micBtn.classList.remove("recording");
    micBtn.title = "Voice to text";
}

micBtn.addEventListener("click", () => {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;

    if (!SpeechRecognition) {
        showFeedback("Voice-to-text is not supported in this browser. Try Chrome or Edge.", true);
        return;
    }

    if (isRecording && recognition) {
        recognition.stop();
        return;
    }

    clearFeedback();
    recognition = new SpeechRecognition();
    recognition.lang = "en-US";
    recognition.interimResults = true;
    recognition.continuous = true;

    voiceBaseText = messageInput.value.trim();
    voiceFinalTranscript = "";

    recognition.onstart = () => {
        isRecording = true;
        micBtn.classList.add("recording");
        micBtn.title = "Stop voice input";
        showFeedback("Listening... Speak now, then review or edit your text before sending.");
    };

    recognition.onresult = event => {
        let interimTranscript = "";
        let finalPart = "";

        for (let i = event.resultIndex; i < event.results.length; i++) {
            const transcript = event.results[i][0].transcript;
            if (event.results[i].isFinal) {
                finalPart += transcript + " ";
            } else {
                interimTranscript += transcript;
            }
        }

        if (finalPart) {
            voiceFinalTranscript += finalPart;
        }

        const combined = [voiceBaseText, voiceFinalTranscript.trim(), interimTranscript.trim()]
            .filter(Boolean)
            .join(" ");

        messageInput.value = combined;
        resizeMessageInput();
    };

    recognition.onerror = event => {
        stopVoiceRecognition();
        if (event.error === "not-allowed" || event.error === "service-not-allowed") {
            showFeedback("Microphone permission denied. Please allow microphone access.", true);
        } else if (event.error === "no-speech") {
            showFeedback("No speech was detected. Please try again.", true);
        } else if (event.error === "audio-capture") {
            showFeedback("No microphone was found on this device.", true);
        } else if (event.error === "network") {
            showFeedback("Voice recognition network error. Check your internet connection.", true);
        } else {
            showFeedback("Voice input error: " + event.error, true);
        }
    };

    recognition.onend = () => {
        stopVoiceRecognition();
        if (!inputFeedback.classList.contains("error")) {
            clearFeedback();
        }
        messageInput.focus();
    };

    try {
        recognition.start();
    } catch (err) {
        stopVoiceRecognition();
        showFeedback("Could not start voice input: " + err.message, true);
    }
});

// --- TEXT TO SPEECH (Web Speech Synthesis API) ---
function cleanTextForSpeech(text) {
    return (text || "")
        .replace(/\[PDF p\.\d+\]/gi, "")
        .replace(/https?:\/\/\S+/g, "")
        .replace(/[*_`#>]/g, "")
        .replace(/\s+/g, " ")
        .trim();
}

function resetTtsButtons() {
    if (activeSpeechBtn) {
        activeSpeechBtn.textContent = "🔊 Listen";
        activeSpeechBtn.classList.remove("active");
    }
    if (activeStopBtn) {
        activeStopBtn.hidden = true;
    }
    activeSpeechBtn = null;
    activeStopBtn = null;
    isSpeechPaused = false;
}

function stopAllSpeech() {
    activeUtteranceId += 1;
    if ("speechSynthesis" in window) {
        window.speechSynthesis.cancel();
    }
    resetTtsButtons();
}

function createTtsControls(rawText) {
    if (!("speechSynthesis" in window)) {
        return null;
    }

    const wrapper = document.createElement("div");
    wrapper.className = "tts-controls";

    const listenBtn = document.createElement("button");
    listenBtn.type = "button";
    listenBtn.className = "tts-btn";
    listenBtn.textContent = "🔊 Listen";
    listenBtn.title = "Read response aloud";

    const stopBtn = document.createElement("button");
    stopBtn.type = "button";
    stopBtn.className = "tts-btn";
    stopBtn.textContent = "⏹ Stop";
    stopBtn.title = "Stop reading";
    stopBtn.hidden = true;

    listenBtn.addEventListener("click", () => {
        const synth = window.speechSynthesis;

        if (activeSpeechBtn === listenBtn) {
            if (isSpeechPaused) {
                synth.resume();
                isSpeechPaused = false;
                listenBtn.textContent = "⏸ Pause";
            } else if (synth.speaking) {
                synth.pause();
                isSpeechPaused = true;
                listenBtn.textContent = "▶ Resume";
            }
            return;
        }

        stopAllSpeech();

        const spokenText = cleanTextForSpeech(rawText);
        if (!spokenText) {
            return;
        }

        const myId = ++activeUtteranceId;
        const utterance = new SpeechSynthesisUtterance(spokenText);
        utterance.lang = "en-US";
        utterance.rate = 1.0;

        activeSpeechBtn = listenBtn;
        activeStopBtn = stopBtn;
        isSpeechPaused = false;

        listenBtn.textContent = "⏸ Pause";
        listenBtn.classList.add("active");
        stopBtn.hidden = false;

        utterance.onend = () => {
            if (myId === activeUtteranceId) {
                resetTtsButtons();
            }
        };

        utterance.onerror = () => {
            if (myId === activeUtteranceId) {
                resetTtsButtons();
            }
        };

        synth.speak(utterance);
    });

    stopBtn.addEventListener("click", () => {
        stopAllSpeech();
    });

    wrapper.appendChild(listenBtn);
    wrapper.appendChild(stopBtn);
    return wrapper;
}

// Send button
sendBtn.addEventListener("click", () => {
    sendMessage(messageInput.value);
});

// Enter to send, Shift + Enter for a new line
messageInput.addEventListener("keydown", event => {
    if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        sendMessage(messageInput.value);
    }
});

// Automatically resize the input
messageInput.addEventListener("input", resizeMessageInput);

// Suggested questions
document.querySelectorAll(".suggestion-card").forEach(button => {
    button.addEventListener("click", () => {
        const question = button.dataset.question;
        sendMessage(question);
    });
});

// Start a new conversation
newChatBtn.addEventListener("click", () => {
    if (!isSending) {
        createNewConversationSession();
    }
});

// Mobile sidebar
menuBtn.addEventListener("click", () => {
    sidebar.classList.toggle("open");
});

// Close sidebar when clicking outside on mobile
document.addEventListener("click", event => {
    if (
        window.innerWidth <= 800 &&
        sidebar.classList.contains("open") &&
        !sidebar.contains(event.target) &&
        !menuBtn.contains(event.target)
    ) {
        sidebar.classList.remove("open");
    }
});

// Initial setup
checkConnection();
setInterval(checkConnection, 15000);

async function initWorkspace() {
    const convs = await refreshConversationList();
    const params = new URLSearchParams(window.location.search);
    const initialQuery = params.get("q");
    const urlConvId = params.get("c");
    const storedConvId = localStorage.getItem(ACTIVE_CONV_KEY);

    if (initialQuery && initialQuery.trim()) {
        await createNewConversationSession();
        sendMessage(initialQuery.trim());
        return;
    }

    const candidateId = urlConvId || storedConvId;
    if (candidateId && convs.some(c => c.id === candidateId)) {
        await loadConversation(candidateId);
        return;
    }

    setActiveConversationId(null);
    messageInput.focus();
}

initWorkspace();
