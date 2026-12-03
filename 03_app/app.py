import os, glob, random, streamlit as st
from google import genai
from google.genai import types

st.set_page_config(page_title="TrauMax • Alberta First Aid & Paramedicine Simulator", page_icon="🚑", layout="centered")
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BRAIN_DIR, SCENARIOS_DIR = os.path.join(BASE_DIR, "01_brain"), os.path.join(BASE_DIR, "02_scenarios")

SCOPES = {
    "Standard / Intermediate First Aid Level C": {
        "brain_file": "02_scope_first_aid_c.txt",
        "scenario_folder": "first_aid",
        "caption": "Canadian Red Cross & Alberta OHS Standard First Aid Level C • Strict Sensory-Only Simulation"
    },
    "Alberta EMR (Rural & Oilfield)": {
        "brain_file": "02_scope_alberta_emr.txt",
        "scenario_folder": "emr",
        "caption": "Alberta EMR Scope • Real-World OHS Incidents • Strict Sensory-Only Simulation"
    }
}

def make_client(k, ms=15000):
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
    client = make_client(k, 12000)
    raw_list = list(client.models.list())
    usable = []
    for m in raw_list:
        n = m.name.replace("models/", "")
        methods = getattr(m, "supported_actions", None) or getattr(m, "supported_generation_methods", None) or []
        if ("gemini" in n.lower() or "gemma" in n.lower()) and (not methods or "generateContent" in methods):
            if not any(x in n.lower() for x in ["embedding", "imagen", "veo", "tts", "audio", "robotics", "computer", "deep-research", "2.0", "2.5-flash-lite", "pro"]):
                usable.append(n)
    def rank(x):
        xl = x.lower()
        if "gemini-3.5-flash-lite" in xl: return (0, x)
        if "gemini-3.5-flash" in xl and "preview" not in xl: return (1, x)
        if "gemini-3" in xl and "flash" in xl: return (2, x)
        if "gemma-3-27b" in xl: return (3, x)
        if "gemma-3-12b" in xl: return (4, x)
        if "gemini-2.5-flash" in xl: return (5, x)
        if "flash" in xl: return (6, x)
        return (7, x)
    usable.sort(key=rank)
    return usable

def ask_with_auto_fallback(clean_key, primary_model, all_models, sys_prompt, messages_list, is_start=False):
    candidates = [primary_model] + [m for m in all_models if m != primary_model][:8]
    last_err = None
    client = make_client(clean_key, 15000)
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
                for m in messages_list:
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
                st.session_state.working_model = m_name
                return resp.text, m_name
        except Exception as e:
            last_err = e
            err_str = str(e).upper()
            if any(code in err_str for code in ["404", "NOT_FOUND", "503", "504", "500", "502", "UNAVAILABLE", "DEADLINE", "TIMEOUT", "429", "RESOURCE_EXHAUSTED", "OVERLOADED"]):
                continue
            raise e
    raise last_err

def start_new_case(clean_key, model_choice, available_models, scope_key, chosen_path):
    st.session_state.system_prompt = load_brain_for_scope(scope_key) + "\n\n=== ACTIVE SCENARIO ===\n\n" + open(chosen_path, encoding="utf-8").read()
    st.session_state.active_scope = scope_key
    st.session_state.last_scenario = chosen_path
    st.session_state.messages = []
    st.session_state.active = True
    st.session_state.debriefed = False
    st.session_state.pending_retry = None
    try:
        reply, _ = ask_with_auto_fallback(clean_key, model_choice, available_models, st.session_state.system_prompt, [], is_start=True)
        st.session_state.messages.append({"role": "assistant", "content": reply})
    except Exception as e:
        st.session_state.active = False
        st.error(f"Dispatch radio temporarily busy—please click Start New Dispatch again. ({e})")

def handle_enter():
    turn_num = len(st.session_state.get("messages", []))
    val = st.session_state.get(f"resp_{turn_num}", "").strip()
    if val:
        st.session_state.pending_input = val

secret_key = ""
try:
    secret_key = st.secrets.get("GEMINI_API_KEY", "")
except Exception:
    secret_key = ""

st.sidebar.title("🚑 Dispatch Control")
selected_scope = st.sidebar.selectbox("Responder Certification Scope", list(SCOPES.keys()), key="sidebar_scope")
if secret_key:
    api_key = secret_key
    st.sidebar.success("✅ Examiner Connected")
else:
    api_key = st.sidebar.text_input("Gemini API Key", type="password")

model_choice, available_models = None, []
if api_key.strip():
    try:
        available_models = fetch_models(api_key.strip())
        if available_models:
            idx = available_models.index(st.session_state.working_model) if st.session_state.get("working_model") in available_models else 0
            if secret_key:
                model_choice = available_models[idx]
            else:
                model_choice = st.sidebar.selectbox("Primary Examiner Engine", available_models, index=idx)
    except Exception as e:
        st.sidebar.error(f"Key error: {e}")

st.sidebar.divider()
paths = get_scenarios_for_scope(selected_scope)
names = [os.path.basename(p).replace(".txt", "").replace("_", " ").title() for p in paths]
mode = st.sidebar.radio("Dispatch Mode", ["Random Dispatch (Blind)", "Select Specific Case"])
sel = paths[names.index(st.sidebar.selectbox("Choose Scenario", names))] if (mode == "Select Specific Case" and paths) else (random.choice(paths) if paths else None)

if st.sidebar.button("🚨 Start / Reset Simulation", use_container_width=True, type="primary"):
    if not api_key or not model_choice:
        st.sidebar.error("Enter API Key first.")
    elif not paths:
        st.sidebar.warning(f"No scenarios added yet for {selected_scope}!")
    else:
        pool = [p for p in paths if p != st.session_state.get("last_scenario")] or paths
        chosen = random.choice(pool) if mode == "Random Dispatch (Blind)" else sel
        start_new_case(api_key.strip(), model_choice, available_models, selected_scope, chosen)

active_scope_display = st.session_state.get("active_scope", selected_scope)
st.title("🚨 TrauMax Simulator")
st.caption(SCOPES[active_scope_display]["caption"])

if not st.session_state.get("active"):
    st.markdown("### Ready for Dispatch")
    main_scope = st.selectbox("Select Responder Certification Level:", list(SCOPES.keys()), index=list(SCOPES.keys()).index(selected_scope), key="main_scope")
    main_paths = get_scenarios_for_scope(main_scope)
    st.caption(f"📚 **{len(main_paths)} scenarios** loaded for **{main_scope}**")
    if st.button("🚨 Start New Dispatch", use_container_width=True, type="primary"):
        if not api_key or not model_choice:
            st.error("Open the sidebar (top-left `>`) and enter your Gemini API Key first.")
        elif not main_paths:
            st.warning(f"No scenarios found for {main_scope}.")
        else:
            start_new_case(api_key.strip(), model_choice, available_models, main_scope, random.choice(main_paths))
            st.rerun()
else:
    ui = st.session_state.pop("pending_input", None)
    if ui:
        if ui == "END SCENARIO":
            st.session_state.debriefed = True
        st.session_state.messages.append({"role": "user", "content": ui})
        try:
            reply, _ = ask_with_auto_fallback(api_key.strip(), model_choice, available_models, st.session_state.system_prompt, st.session_state.messages, is_start=False)
            st.session_state.messages.append({"role": "assistant", "content": reply})
        except Exception:
            st.session_state.messages.pop()
            st.session_state.pending_retry = ui

    for m in st.session_state.messages:
        msg_box = st.chat_message(m["role"], avatar="🩺" if m["role"] == "assistant" else "🧑‍⚕️")
        msg_box.markdown(m["content"])

