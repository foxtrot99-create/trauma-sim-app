import os, glob, random, streamlit as st
from google import genai
from google.genai import types

st.set_page_config(page_title="TrauMax • Free Interactive First Aid, Alberta EMR & US EMT Simulator", page_icon="🚑", layout="centered")
BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BRAIN, SCEN = os.path.join(BASE, "01_brain"), os.path.join(BASE, "02_scenarios")
FEEDBACK_URL = "https://forms." + "gle/KFQzbCztRwSjy5jb6"

REGIONS = {
    "🇨🇦 Canada (Red Cross & Alberta EMR)": {
        "Standard / Intermediate First Aid Level C": ("02_scope_first_aid_c.txt", "first_aid", "Canadian Red Cross & Alberta OHS Standard First Aid Level C"),
        "Alberta EMR (Emergency Medical Responder)": ("02_scope_alberta_emr.txt", "emr", "Alberta EMR Scope • Real-World Field & Standby Simulation")
    },
    "🇺🇸 United States (AHA / Red Cross & NREMT)": {
        "US First Aid / CPR / AED (AHA & Red Cross)": ("02_scope_us_first_aid.txt", "first_aid", "US AHA & American Red Cross First Aid / CPR / AED Scope"),
        "US EMT-Basic (NREMT Scope)": ("02_scope_us_emt_basic.txt", "emr", "US NREMT EMT-Basic Scope • Field, Transport & Standby Simulation")
    }
}
SETTINGS = {"All Scenarios (Mixed)": "all", "Oilfield & Industrial Standby": "oilfield", "US Oilfield & Industrial (OSHA / CSB / BSEE)": "us_oilfield", "Non-Emergency Medical Transport (NEMT)": "nemt", "Event & Community Medical Standby": "event"}

def is_prehospital(s):
    return "EMR" in s or "EMT" in s

def load_brain(reg, s):
    fn = REGIONS[reg][s][0]
    return "\n\n===\n\n".join(open(os.path.join(BRAIN, f), encoding="utf-8").read() for f in ["01_examiner_rules.txt", fn, "03_debrief_rubric.txt"] if os.path.exists(os.path.join(BRAIN, f)))

def get_paths(reg, s, stg="all"):
    p = sorted(glob.glob(os.path.join(SCEN, REGIONS[reg][s][1], "*.txt")))
    if not is_prehospital(s) or stg == "all": return p
    if stg in ("us_oilfield", "nemt", "event"): return [x for x in p if os.path.basename(x).lower().startswith(stg + "_")]
    return [x for x in p if not os.path.basename(x).lower().startswith(("us_oilfield_", "nemt_", "event_"))]

@st.cache_data(ttl=120, show_spinner=False)
def fetch_models(k):
    c = genai.Client(api_key=k, http_options=types.HttpOptions(timeout=11000))
    u = [m.name.replace("models/", "") for m in c.models.list() if ("gemini" in m.name.lower() or "gemma" in m.name.lower()) and not any(x in m.name.lower() for x in ["embedding", "imagen", "veo", "tts", "audio", "robotics", "computer", "deep-research", "2.0"])]
    u.sort(key=lambda x: (0 if x == "gemini-2.5-flash" else 1 if x == "gemini-2.5-flash-lite" else 2 if "2.5-flash" in x else 3 if "gemma-3-27b" in x else 4, x))
    return u

def ask_ai(key, primary, all_m, sys_p, msgs, start=False):
    c = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=12000))
    err = None
    for m in ([primary] + [x for x in all_m if x != primary][:4]):
        try:
            g = "gemma" in m.lower()
            pr = ("SYSTEM RULES & SCENARIO:\n" + sys_p + "\n\nBegin simulation now. Deliver ONLY initial dispatch/scene alert and ask What would you like to do next?") if g else "Begin simulation now. Deliver ONLY initial dispatch/scene alert and ask What would you like to do next?"
            h = ([types.Content(role="user", parts=[types.Part.from_text(text="FOLLOW STRICTLY:\n" + sys_p)]), types.Content(role="model", parts=[types.Part.from_text(text="Understood.")])] if g else []) + [types.Content(role="user" if x["role"] == "user" else "model", parts=[types.Part.from_text(text=x["content"])]) for x in msgs]
            r = c.models.generate_content(model=m, contents=pr if start else h, config=None if g else types.GenerateContentConfig(system_instruction=sys_p, temperature=0.3))
            if r and r.text:
                st.session_state.working_model = m
                return r.text
        except Exception as e:
            err = e
            if any(k in str(e).upper() for k in ["404", "NOT_FOUND", "503", "504", "500", "502", "UNAVAILABLE", "DEADLINE", "TIMEOUT", "429", "RESOURCE_EXHAUSTED"]): continue
            raise e
    raise err

def has_debrief(t):
    u = t.upper()
    return ("FINAL OUTCOME" in u or "OUTCOME" in u) and ("TAKEAWAYS" in u or "AUDIT" in u)

def begin_case(key, model, models, reg, s, stg, path):
    st.session_state.sys = load_brain(reg, s) + "\n\n=== ACTIVE SCENARIO ===\n\n" + open(path, encoding="utf-8").read()
    st.session_state.active_reg, st.session_state.active_scope, st.session_state.active_setting, st.session_state.last_path = reg, s, stg, path
    st.session_state.msgs, st.session_state.active, st.session_state.debriefed, st.session_state.retry = [], True, False, None
    try:
        st.session_state.msgs.append({"role": "assistant", "content": ask_ai(key, model, models, st.session_state.sys, [], True)})
    except Exception as e:
        st.session_state.active, st.session_state.start_err = False, f"Dispatch busy—tap Start again. ({e})"
sk = st.secrets.get("GEMINI_API_KEY", "") if hasattr(st, "secrets") else ""
st.sidebar.title("🚑 Dispatch Control")
reg = st.sidebar.selectbox("Protocol Region", list(REGIONS.keys()))
scope = st.sidebar.selectbox("Certification Scope", list(REGIONS[reg].keys()))
sb_lbl = st.sidebar.selectbox("Practice Setting", list(SETTINGS.keys())) if is_prehospital(scope) else "All Scenarios (Mixed)"
sb_stg = SETTINGS[sb_lbl]
api_key = sk if sk else st.sidebar.text_input("Gemini API Key", type="password")
if sk: st.sidebar.success("✅ Examiner Connected")

models = fetch_models(api_key.strip()) if api_key.strip() else []
idx = models.index(st.session_state.working_model) if st.session_state.get("working_model") in models else 0
model = models[idx] if (sk and models) else (st.sidebar.selectbox("Engine", models, index=idx) if models else None)
paths = get_paths(reg, scope, sb_stg)
names = [os.path.basename(p).replace(".txt", "").replace("_", " ").title() for p in paths]
mode = st.sidebar.radio("Dispatch Mode", ["Random Dispatch (Blind)", "Select Specific Case"])
sel = paths[names.index(st.sidebar.selectbox("Choose Scenario", names))] if (mode == "Select Specific Case" and paths) else (random.choice(paths) if paths else None)

if st.sidebar.button("🚨 Start / Reset Simulation", use_container_width=True, type="primary") and api_key and model and paths:
    begin_case(api_key.strip(), model, models, reg, scope, sb_stg, random.choice([p for p in paths if p != st.session_state.get("last_path")] or paths) if mode == "Random Dispatch (Blind)" else sel)
    st.rerun()
st.sidebar.link_button("💬 Send Feedback / Request Scenarios", FEEDBACK_URL, use_container_width=True)

cur_reg, cur_scope, cur_stg = st.session_state.get("active_reg", reg), st.session_state.get("active_scope", scope), st.session_state.get("active_setting", sb_stg)
st.title("🚨 TrauMax - Interactive\n\nEmergency & First Aid Simulator")

st.caption("🇨🇦 **TrauMax Canada:** Canadian Red Cross & Alberta OHS First Aid Level C • Alberta EMR Simulation")
st.caption("🇺🇸 **TrauMax USA:** AHA & American Red Cross First Aid / CPR / AED • NREMT EMT-Basic Simulation")


if not st.session_state.get("active"):
    st.markdown("### Ready for Dispatch")
    m_reg = st.selectbox("Select Protocol Region:", list(REGIONS.keys()), index=list(REGIONS.keys()).index(reg))
    m_scope = st.selectbox("Select Certification Level:", list(REGIONS[m_reg].keys()), index=list(REGIONS[m_reg].keys()).index(scope) if m_reg == reg else 0)
    m_lbl = st.selectbox("Select Practice Setting:", list(SETTINGS.keys()), index=list(SETTINGS.keys()).index(sb_lbl)) if is_prehospital(m_scope) else "All Scenarios (Mixed)"
    m_stg = SETTINGS[m_lbl]
    m_paths = get_paths(m_reg, m_scope, m_stg)
    st.caption(f"📚 **{len(m_paths)} scenarios** loaded for **{m_scope}**" + (f" • **{m_lbl}**" if is_prehospital(m_scope) else ""))
    if st.session_state.get("start_err"): st.error(st.session_state.pop("start_err"))
    if st.button("🚨 Start New Dispatch", use_container_width=True, type="primary") and api_key and model and m_paths:
        begin_case(api_key.strip(), model, models, m_reg, m_scope, m_stg, random.choice(m_paths))
        st.rerun()
    st.link_button("💬 Send Feedback / Request Scenarios", FEEDBACK_URL, use_container_width=True)
else:
    typed = st.chat_input("State your exact actions, assessments, and tools...") if not st.session_state.get("debriefed") else None
    ui = typed.strip() if typed else st.session_state.pop("queued", None)
    if ui:
        st.session_state.msgs.append({"role": "user", "content": ui})
        try:
            reply = ask_ai(api_key.strip(), model, models, st.session_state.sys, st.session_state.msgs)
            if ("DEBRIEF COMPLETE" in reply.upper() or "TAKE OVER FROM HERE" in reply.upper() or ui == "END SCENARIO") and not has_debrief(reply):
                forced = st.session_state.msgs + [{"role": "assistant", "content": reply}, {"role": "user", "content": "Print the COMPLETE Structured Debrief from 03_debrief_rubric.txt with all sections. Do NOT skip any section."}]
                reply = reply.replace("Debrief complete. Click 🚨 Next Scenario whenever you are ready for your next scenario.", "").strip() + "\n\n---\n\n" + ask_ai(api_key.strip(), model, models, st.session_state.sys, forced)
            st.session_state.msgs.append({"role": "assistant", "content": reply})
            if has_debrief(reply) or "DEBRIEF COMPLETE" in reply.upper() or ui == "END SCENARIO": st.session_state.debriefed = True
            st.rerun()
        except Exception:
            st.session_state.msgs.pop()
            st.session_state.retry = ui

    for m in st.session_state.msgs:
        st.chat_message(m["role"], avatar="🩺" if m["role"] == "assistant" else "🧑‍⚕️").markdown(m["content"])

    if st.session_state.get("debriefed"):
        st.success("✅ **Scenario Complete!** Ready for another call?")
        if st.button("🚨 Start Next Scenario", use_container_width=True, type="primary", key="next_done"):
            c_paths = get_paths(cur_reg, cur_scope, cur_stg)
            begin_case(api_key.strip(), model, models, cur_reg, cur_scope, cur_stg, random.choice([p for p in c_paths if p != st.session_state.get("last_path")] or c_paths))
            st.rerun()
        st.link_button("💬 Send Feedback / Request Scenarios", FEEDBACK_URL, use_container_width=True)
    else:
        done = st.session_state.get("debriefed", False)
        hint = "Scenario complete — click Start Next Scenario below." if done else "State your exact actions, assessments, and tools..."
            typed = st.chat_input(hint, disabled=done, key="main_chat_input")

        ui = typed.strip() if typed else st.session_state.pop("queued", None)
    if ui:
        st.session_state.msgs.append({"role": "user", "content": ui})
        try:
            reply = ask_ai(api_key.strip(), model, models, st.session_state.sys, st.session_state.msgs)
            if ("DEBRIEF COMPLETE" in reply.upper() or "TAKE OVER FROM HERE" in reply.upper() or ui == "END SCENARIO") and not has_debrief(reply):
                forced = st.session_state.msgs + [{"role": "assistant", "content": reply}, {"role": "user", "content": "Print the COMPLETE Structured Debrief from 03_debrief_rubric.txt with all sections. Do NOT skip any section."}]
                reply = reply.replace("Debrief complete. Click 🚨 Next Scenario whenever you are ready for your next scenario.", "").strip() + "\n\n---\n\n" + ask_ai(api_key.strip(), model, models, st.session_state.sys, forced)
            st.session_state.msgs.append({"role": "assistant", "content": reply})
            if has_debrief(reply) or "DEBRIEF COMPLETE" in reply.upper() or ui == "END SCENARIO":
                st.session_state.debriefed = True
            st.rerun()
        except Exception:
            st.session_state.msgs.pop()
            st.session_state.retry = ui

    for m in st.session_state.msgs:
        st.chat_message(m["role"], avatar="🩺" if m["role"] == "assistant" else "🧑‍⚕️").markdown(m["content"])

    if st.session_state.get("debriefed"):
        st.success("✅ **Scenario Complete!** Ready for another call?")
        if st.button("🚨 Start Next Scenario", use_container_width=True, type="primary", key="next_done"):
            c_paths = get_paths(cur_reg, cur_scope, cur_stg)
            begin_case(api_key.strip(), model, models, cur_reg, cur_scope, cur_stg, random.choice([p for p in c_paths if p != st.session_state.get("last_path")] or c_paths))
            st.rerun()
        st.link_button("💬 Send Feedback / Request Scenarios", FEEDBACK_URL, use_container_width=True)
    else:
        c1, c2, c3 = st.columns(3)
        if c1.button("💡 Field Hint", use_container_width=True): st.session_state.queued = "FIELD HINT"; st.rerun()
        if c2.button("📋 End & Debrief", use_container_width=True): st.session_state.queued = "END SCENARIO"; st.rerun()
        if c3.button("⏭️ Skip Call", use_container_width=True):
            c_paths = get_paths(cur_reg, cur_scope, cur_stg)
            begin_case(api_key.strip(), model, models, cur_reg, cur_scope, cur_stg, random.choice([p for p in c_paths if p != st.session_state.get("last_path")] or c_paths))
            st.rerun()
        if st.session_state.get("retry"):
            st.warning("⚠️ Dispatch radio hit a brief traffic spike. Your message was saved.")
            if st.button("🔄 Retry Last Transmission", use_container_width=True, type="primary"):
                st.session_state.queued, st.session_state.retry = st.session_state.retry, None
                st.rerun()

    st.components.v1.html(
        f"<script>setTimeout(()=>{{const m=window.parent.document.querySelector('section.main');if(m)m.scrollTo({{top:m.scrollHeight,behavior:'smooth'}});}},150);</script><!--{len(st.session_state.msgs)}-->",
        height=0,
    )

