import os, glob, random, streamlit as st
from google import genai
from google.genai import types

st.set_page_config(page_title="Alberta Trauma & First Aid Simulator v1.1", page_icon="🚑", layout="centered")
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BRAIN_DIR, SCENARIOS_DIR = os.path.join(BASE_DIR, "01_brain"), os.path.join(BASE_DIR, "02_scenarios")

SCOPES = {
    "Standard / Intermediate First Aid Level C": {
        "brain_file": "02_scope_first_aid_c.txt",
        "scenario_folder": "first_aid",
        "caption": "Canadian Red Cross & Alberta OHS Standard First Aid Level C • Sensory-Only Simulation (v1.1)"
    },
    "Alberta EMR (Rural & Oilfield)": {
        "brain_file": "02_scope_alberta_emr.txt",
        "scenario_folder": "emr",
        "caption": "Alberta EMR Scope • Real-World OHS Incidents • Sensory-Only Simulation (v1.1)"
    }
}

def make_client(k, ms=45000):
    return genai.Client(api_key=k, http_options=types.HttpOptions(timeout=ms))

def load_brain_for_scope(scope_key):
    scope_file = SCOPES[scope_key]["brain_file"]
    files = [
        os.path.join(BRAIN_DIR, "01_examiner_rules.txt"),
        os.path.join(BRAIN_DIR, scope_file),
        os.path.join(BRAIN_DIR, "03_debrief_rubric.txt")
    ]
    return "\n\n===\n\n".join(open(p, encoding="utf-8").read() for p in files if os.path.exists(p))

def get_scenarios_for_scope(scope_key):
    folder = os.path.join(SCENARIOS_DIR, SCOPES[scope_key]["scenario_folder"])
    return sorted(glob.glob(os.path.join(folder, "*.txt")))

@st.cache_data(ttl=300, show_spinner=False)
def fetch_models(k):
    client = make_client(k, 15000)
    raw_list = list(client.models.list())
    usable = []
    for m in raw_list:
        n = m.name.replace("models/", "")
        methods = getattr(m, "supported_actions", None) or getattr(m, "supported_generation_methods", None) or []
        if ("gemini" in n.lower() or "gemma" in n.lower()) and (not methods or "generateContent" in methods):
            if not any(x in n.lower() for x in ["embedding", "imagen", "veo", "tts", "audio", "robotics", "computer", "deep-research", "2.0", "2.5"]):
                usable.append(n)
    usable.sort(key=lambda x: (0 if "gemma-3-27b" in x else (1 if "gemma-3-12b" in x else (2 if "flash" in x and "preview" not in x else 3)), x))
    return usable

def ask_with_auto_fallback(clean_key, primary_model, all_models, sys_prompt, messages_list, is_start=False, audio_bytes=None, audio_mime="audio/wav"):
    if audio_bytes:
        gemini_only = [m for m in all_models if "gemini" in m.lower()]
        candidates = (gemini_only if gemini_only else all_models)[:6]
    else:
        candidates = [primary_model] + [m for m in all_models if m != primary_model][:5]

    last_err = None
    client = make_client(clean_key, 45000)
    for m_name in candidates:
        try:
            if is_start:
                if "gemma" in m_name.lower():
                    resp = client.models.generate_content(
                        model=m_name,
                        contents="SYSTEM RULES & SCENARIO:\n" + sys_prompt + "\n\nBegin simulation now. Deliver ONLY initial dispatch/scene alert and ask What do you do?"
                    )
                else:
                    resp = client.models.generate_content(
                        model=m_name,
                        contents="Begin simulation now. Deliver ONLY initial dispatch/scene alert and ask What do you do?",
                        config=types.GenerateContentConfig(system_instruction=sys_prompt, temperature=0.3)
                    )
            else:
                hist = []
                if "gemma" in m_name.lower():
                    hist.append(types.Content(role="user", parts=[types.Part.from_text(text="FOLLOW STRICTLY:\n" + sys_prompt)]))
                    hist.append(types.Content(role="model", parts=[types.Part.from_text(text="Understood.")]))
                for idx, m in enumerate(messages_list):
                    is_last_user = (idx == len(messages_list) - 1) and (m["role"] == "user") and (audio_bytes is not None)
                    if is_last_user:
                        hist.append(types.Content(
                            role="user",
                            parts=[
                                types.Part.from_text(text="The responder spoke their actions aloud in this audio clip. Listen carefully to every action, assessment, and tool they state, and respond strictly as the trauma simulation examiner."),
                                types.Part.from_bytes(data=audio_bytes, mime_type=audio_mime)
                            ]
                        ))
                    else:
                        hist.append(types.Content(role="user" if m["role"] == "user" else "model", parts=[types.Part.from_text(text=m["content"])]))
                if "gemma" in m_name.lower():
                    resp = client.models.generate_content(model=m_name, contents=hist)
                else:
                    resp = client.models.generate_content(
                        model=m_name,
                        contents=hist,
                        config=types.GenerateContentConfig(system_instruction=sys_prompt, temperature=0.3)
                    )
            if resp and resp.text:
                if not audio_bytes:
                    st.session_state.working_model = m_name
                return resp.text, m_name
        except Exception as e:
            last_err = e
            if any(code in str(e) for code in ["503", "504", "UNAVAILABLE", "DEADLINE_EXCEEDED", "429", "400", "INVALID_ARGUMENT"]):
                continue
            raise e
    raise last_err

secret_key = ""
try:
    secret_key = st.secrets.get("GEMINI_API_KEY", "")
except Exception:
    secret_key = ""

api_key = secret_key
if not secret_key:
    with st.sidebar:
        st.title("🔑 Local Setup")
        api_key = st.text_input("Gemini API Key", type="password")

model_choice, available_models = None, []
if api_key.strip():
    try:
        available_models = fetch_models(api_key.strip())
        if available_models:
            idx = available_models.index(st.session_state.working_model) if st.session_state.get("working_model") in available_models else 0
            model_choice = available_models[idx]
    except Exception as e:
        st.error(f"Connection error: {e}")

active_scope_display = st.session_state.get("active_scope", "Standard / Intermediate First Aid Level C")
st.title("🚨 Alberta Trauma & First Aid Sim v1.1")
st.caption(SCOPES[active_scope_display]["caption"])

if not st.session_state.get("active"):
    selected_scope = st.radio("1. Select Responder Certification Scope:", list(SCOPES.keys()), index=0)
    paths = get_scenarios_for_scope(selected_scope)
    names = [os.path.basename(p).replace(".txt", "").replace("_", " ").title() for p in paths]
    
    st.caption(f"Available Scenarios in this scope: **{len(paths)}**")
    mode = st.radio("2. Dispatch Mode:", ["Random Dispatch (Blind)", "Select Specific Case"], horizontal=True)
    sel = paths[names.index(st.selectbox("Choose Scenario:", names))] if (mode == "Select Specific Case" and paths) else (random.choice(paths) if paths else None)

    if st.button("🚨 Start Simulation", use_container_width=True, type="primary"):
        if not api_key or not model_choice:
            st.error("Examiner key not connected yet.")
        elif not paths:
            st.warning(f"No scenarios found for {selected_scope}.")
        else:
            chosen = random.choice(paths) if mode == "Random Dispatch (Blind)" else sel
            st.session_state.system_prompt = load_brain_for_scope(selected_scope) + "\n\n=== ACTIVE SCENARIO ===\n\n" + open(chosen, encoding="utf-8").read()
            st.session_state.active_scope = selected_scope
            st.session_state.messages = []
            st.session_state.audio_counter = 0
            st.session_state.active = True
            try:
                with st.spinner("Connecting to dispatch..."):
                    reply, used_m = ask_with_auto_fallback(api_key.strip(), model_choice, available_models, st.session_state.system_prompt, [], is_start=True)
                st.session_state.messages.append({"role": "assistant", "content": reply})
                st.rerun()
            except Exception as e:
                st.session_state.active = False
                st.error(f"Connection issue: {e}")
else:
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("💡 Field Hint", use_container_width=True):
            st.session_state.trigger_hint = True
            st.rerun()
    with col2:
        if st.button("📋 End & Debrief", use_container_width=True):
            st.session_state.trigger_debrief = True
            st.rerun()
    with col3:
        if st.button("🔄 New Dispatch", use_container_width=True):
            st.session_state.active = False
            st.session_state.messages = []
            st.rerun()

    st.divider()
    for m in st.session_state.messages:
        with st.chat_message(m["role"], avatar="🩺" if m["role"] == "assistant" else "🧑‍⚕️"):
            st.markdown(m["content"])

    audio_val = None
    if hasattr(st, "audio_input"):
        with st.expander("🎤 Voice Input (Tap Mic -> Speak -> Tap Stop to Send)"):
            audio_val = st.audio_input("Record field transmission", key=f"mic_{st.session_state.get('audio_counter', 0)}")

    typed_val = st.chat_input("Type your exact actions, assessments, and tools...")

    user_text = None
    audio_bytes = None
    audio_mime = "audio/wav"

    if st.session_state.get("trigger_debrief"):
        user_text = "END SCENARIO"
        st.session_state.trigger_debrief = False
    elif st.session_state.get("trigger_hint"):
        user_text = "FIELD HINT REQUESTED: Give me one brief, encouraging clinical nudge toward the next uncompleted priority without giving away the answer."
