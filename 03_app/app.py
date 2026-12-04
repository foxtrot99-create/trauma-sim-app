import os, glob, random, streamlit as st
from google import genai
from google.genai import types

st.set_page_config(page_title="TrauMax • Alberta First Aid & Paramedicine Simulator", page_icon="🚑", layout="centered")
st.markdown("<style>[data-testid='InputInstructions'] { display: none; }</style>", unsafe_allow_html=True)
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BRAIN_DIR, SCENARIOS_DIR = os.path.join(BASE_DIR, "01_brain"), os.path.join(BASE_DIR, "02_scenarios")

SCOPES = {
    "Standard / Intermediate First Aid Level C": {"brain": "02_scope_first_aid_c.txt", "folder": "first_aid", "cap": "Canadian Red Cross & Alberta OHS Standard First Aid Level C • Strict Sensory-Only Simulation"},
    "Alberta EMR (Rural & Oilfield)": {"brain": "02_scope_alberta_emr.txt", "folder": "emr", "cap": "Alberta EMR Scope • Real-World OHS Incidents • Strict Sensory-Only Simulation"}
}

def load_brain(scope_key):
    files = [os.path.join(BRAIN_DIR, "01_examiner_rules.txt"), os.path.join(BRAIN_DIR, SCOPES[scope_key]["brain"]), os.path.join(BRAIN_DIR, "03_debrief_rubric.txt")]
    return "\n\n===\n\n".join(open(p, encoding="utf-8").read() for p in files if os.path.exists(p))

def get_paths(scope_key):
    return sorted(glob.glob(os.path.join(SCENARIOS_DIR, SCOPES[scope_key]["folder"], "*.txt")))

@st.cache_data(ttl=120, show_spinner=False)
def fetch_models_v2(k):
    client = genai.Client(api_key=k, http_options=types.HttpOptions(timeout=11000))
    usable = []
    for m in client.models.list():
        n = m.name.replace("models/", "")
        methods = getattr(m, "supported_actions", None) or getattr(m, "supported_generation_methods", None) or []
        if ("gemini" in n.lower() or "gemma" in n.lower()) and (not methods or "generateContent" in methods):
            if not any(x in n.lower() for x in ["embedding", "imagen", "veo", "tts", "audio", "robotics", "computer", "deep-research", "2.0"]):
                usable.append(n)
    def rank(x):
        xl = x.lower()
        if xl == "gemini-2.5-flash": return (0, x)
        if xl == "gemini-2.5-flash-lite": return (1, x)
        if "2.5-flash" in xl and "lite" not in xl: return (2, x)
        if "2.5-flash-lite" in xl: return (3, x)
        if "flash" in xl and "pro" not in xl: return (4, x)
        if "gemma-3-27b" in xl: return (5, x)
        if "2.5-pro" in xl: return (6, x)
        return (7, x)
    usable.sort(key=rank)
    return usable

def ask_ai(key, primary, all_models, sys_prompt, msgs, is_start=False):
    candidates = [primary] + [m for m in all_models if m != primary][:5]
    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=11000))
    last_err = None
    for m_name in candidates:
        try:
            if is_start:
                prompt = ("SYSTEM RULES & SCENARIO:\n" + sys_prompt + "\n\nBegin simulation now. Deliver ONLY initial dispatch/scene alert and ask What do you do?") if "gemma" in m_name.lower() else "Begin simulation now. Deliver ONLY initial dispatch/scene alert and ask What do you do?"
                cfg = None if "gemma" in m_name.lower() else types.GenerateContentConfig(system_instruction=sys_prompt, temperature=0.3)
                resp = client.models.generate_content(model=m_name, contents=prompt, config=cfg)
            else:
                hist = [types.Content(role="user", parts=[types.Part.from_text(text="FOLLOW STRICTLY:\n" + sys_prompt)]), types.Content(role="model", parts=[types.Part.from_text(text="Understood.")])] if "gemma" in m_name.lower() else []
                for m in msgs:
                    hist.append(types.Content(role="user" if m["role"] == "user" else "model", parts=[types.Part.from_text(text=m["content"])]))
                cfg = None if "gemma" in m_name.lower() else types.GenerateContentConfig(system_instruction=sys_prompt, temperature=0.3)
                resp = client.models.generate_content(model=m_name, contents=hist, config=cfg)
            if resp and resp.text:
                st.session_state.working_model = m_name
                return resp.text
        except Exception as e:
            last_err = e
            if any(c in str(e).upper() for c in ["404", "NOT_FOUND", "503", "504", "500", "502", "UNAVAILABLE", "DEADLINE", "TIMEOUT", "429", "RESOURCE_EXHAUSTED"]):
                continue
            raise e
    raise last_err

def begin_case(key, model, models, scope_key, path):
    st.session_state.sys = load_brain(scope_key) + "\n\n=== ACTIVE SCENARIO ===\n\n" + open(path, encoding="utf-8").read()
    st.session_state.active_scope, st.session_state.last_path = scope_key, path
    st.session_state.msgs, st.session_state.active, st.session_state.debriefed, st.session_state.retry = [], True, False, None
    try:
        st.session_state.msgs.append({"role": "assistant", "content": ask_ai(key, model, models, st.session_state.sys, [], True)})
    except Exception as e:
        st.session_state.active = False
        st.session_state.start_err = f"Dispatch radio busy—please click Start New Dispatch again. ({e})"

def on_enter():
    val = st.session_state.get(f"box_{len(st.session_state.get('msgs', []))}", "").strip()
    if val:
        st.session_state.queued = val

secret_key = st.secrets.get("GEMINI_API_KEY", "") if hasattr(st, "secrets") else ""
st.sidebar.title("🚑 Dispatch Control")
scope = st.sidebar.selectbox("Responder Certification Scope", list(SCOPES.keys()))
api_key = secret_key if secret_key else st.sidebar.text_input("Gemini API Key", type="password")
if secret_key:
    st.sidebar.success("✅ Examiner Connected")

models = []
if api_key.strip():
    try:
        models = fetch_models_v2(api_key.strip())
    except Exception as e:
        st.sidebar.error(f"Key check error: {e}")

idx = models.index(st.session_state.working_model) if st.session_state.get("working_model") in models else 0
model = models[idx] if (secret_key and models) else (st.sidebar.selectbox("Engine", models, index=idx) if models else None)

paths = get_paths(scope)
names = [os.path.basename(p).replace(".txt", "").replace("_", " ").title() for p in paths]
mode = st.sidebar.radio("Dispatch Mode", ["Random Dispatch (Blind)", "Select Specific Case"])
sel = paths[names.index(st.sidebar.selectbox("Choose Scenario", names))] if (mode == "Select Specific Case" and paths) else (random.choice(paths) if paths else None)

if st.sidebar.button("🚨 Start / Reset Simulation", use_container_width=True, type="primary"):
    if not api_key or not model:
        st.sidebar.error("API Key or engine not ready yet.")
    elif paths:
        pool = [p for p in paths if p != st.session_state.get("last_path")] or paths
        begin_case(api_key.strip(), model, models, scope, random.choice(pool) if mode == "Random Dispatch (Blind)" else sel)

cur_scope = st.session_state.get("active_scope", scope)
st.title("🚨 TrauMax Simulator")
st.caption(SCOPES[cur_scope]["cap"])

if not st.session_state.get("active"):
    st.markdown("### Ready for Dispatch")
    m_scope = st.selectbox("Select Responder Certification Level:", list(SCOPES.keys()), index=list(SCOPES.keys()).index(scope))
    m_paths = get_paths(m_scope)
    st.caption(f"📚 **{len(m_paths)} scenarios** loaded for **{m_scope}**")
    if st.session_state.get("start_err"):
        st.error(st.session_state.pop("start_err"))
    if st.button("🚨 Start New Dispatch", use_container_width=True, type="primary"):
        if not api_key or not model:
            st.error("Examiner key is still connecting—wait 3 seconds and click Start New Dispatch again.")
        elif not m_paths:
            st.warning(f"No scenarios found for {m_scope}.")
        else:
            begin_case(api_key.strip(), model, models, m_scope, random.choice(m_paths))
            st.rerun()
else:
    ui = st.session_state.pop("queued", None)
    if ui:
        if ui == "END SCENARIO":
            st.session_state.debriefed = True
        st.session_state.msgs.append({"role": "user", "content": ui})
        try:
            reply = ask_ai(api_key.strip(), model, models, st.session_state.sys, st.session_state.msgs)
            st.session_state.msgs.append({"role": "assistant", "content": reply})
            if "DEBRIEF COMPLETE" in reply.upper():
                st.session_state.debriefed = True
        except Exception:
            st.session_state.msgs.pop()
            st.session_state.retry = ui

    for m in st.session_state.msgs:
        st.chat_message(m["role"], avatar="🩺" if m["role"] == "assistant" else "🧑‍⚕️").markdown(m["content"])

    if st.session_state.get("debriefed"):
        st.success("✅ **Scenario Complete!** Ready for another call?")
        if st.button("🚨 Start Next Scenario", use_container_width=True, type="primary"):
            c_paths = get_paths(cur_scope)
            pool = [p for p in c_paths if p != st.session_state.get("last_path")] or c_paths
            begin_case(api_key.strip(), model, models, cur_scope, random.choice(pool))
            st.rerun()
    else:
        txt = st.text_input("Your Response (press Enter or click Send Action):", key=f"box_{len(st.session_state.msgs)}", on_change=on_enter, placeholder="State your exact actions, assessments, and tools...")
        if st.button("📡 Send Action", use_container_width=True, type="primary") and txt.strip():
            st.session_state.queued = txt.strip()
            st.rerun()

        c1, c2, c3 = st.columns(3)
        if c1.button("💡 Field Hint", use_container_width=True):
            st.session_state.queued = "FIELD HINT"
            st.rerun()
        if c2.button("📋 End & Debrief", use_container_width=True):
            st.session_state.queued = "END SCENARIO"
            st.rerun()
        if c3.button("🚨 Next Scenario", use_container_width=True):
            c_paths = get_paths(cur_scope)
            pool = [p for p in c_paths if p != st.session_state.get("last_path")] or c_paths
            begin_case(api_key.strip(), model, models, cur_scope, random.choice(pool))
