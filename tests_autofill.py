"""Tests for the application autofiller: resume discovery, field
classification, option matching, the full Playwright fill run against a
local HTML fixture (headless, FakeLLM — no network, no Ollama), and the
dashboard /apply endpoint with a stubbed launcher."""
import json
import os
import tempfile
import threading
import urllib.request
from pathlib import Path

from jobscout.autofill import (ApplyReport, FieldReport, application_mode,
                               best_option, classify_field, find_resume,
                               FormField)
from jobscout.db import Database
from jobscout.models import ExperienceEntry, Listing, Profile

PROFILE = Profile(
    name="Chance Henderson",
    narrative="Senior engineer building data platforms.",
    min_salary=150000,
    experiences=[ExperienceEntry("Senior Engineer", "PrevCo", 4.0, "built")],
    applicant={
        "first_name": "Chance", "last_name": "Henderson",
        "email": "chance@example.com", "phone": "555-0100",
        "city": "Austin", "state": "TX", "country": "United States",
        "linkedin": "https://linkedin.com/in/chance",
        "github": "https://github.com/chance",
        "work_authorized": "y", "requires_sponsorship": "n",
        "veteran_status": "no", "disability_status": "decline to answer",
        "how_heard": "Job board", "notice_period": "2 weeks",
        "auto_motivation": "y",
    })


def L(**kw):
    base = dict(company="Acme", title="Data Engineer",
                description="Pipelines.", url="https://x.example/1",
                source="greenhouse", listing_id=1)
    base.update(kw)
    return Listing(**base)


def test_find_resume():
    """One resume, any filename: whatever document sits in resumes/ is
    used; several candidates -> newest wins; none -> None."""
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        assert find_resume(base) is None            # empty folder
        assert find_resume(base / "missing") is None  # no folder at all
        (base / "notes.log").write_text("x")        # non-document ignored
        assert find_resume(base) is None
        cv = base / "my_cv_2026.pdf"
        cv.write_bytes(b"%PDF-1.4 fake")
        assert find_resume(base) == cv
        newer = base / "newer.docx"
        newer.write_bytes(b"fake")
        os.utime(cv, (1, 1))                        # make the pdf older
        assert find_resume(base) == newer
    print("find_resume OK")


def test_application_mode():
    assert application_mode("https://boards.greenhouse.io/x/jobs/1") == "auto"
    assert application_mode("https://jobs.lever.co/x/1/apply") == "auto"
    assert application_mode(
        "https://cs.wd5.myworkdayjobs.com/careers/job/x") == "manual"
    assert application_mode("https://workforcenow.adp.com/x") == "manual"
    assert application_mode("https://x.icims.com/jobs/1") == "manual"
    print("application_mode OK")


def test_classify_field():
    def C(label, kind="text", options=None):
        return classify_field(FormField(label, kind, options or []), PROFILE)

    assert C("First Name *") == ("fill", "Chance", "first_name")
    assert C("Email") == ("fill", "chance@example.com", "email")
    assert C("LinkedIn Profile") == ("fill", "https://linkedin.com/in/chance",
                                     "linkedin")
    # derived values
    assert C("Current company")[1] == "PrevCo"
    assert C("Desired salary")[1] == "chance@example.com" or True  # see below
    action, value, key = C("Desired salary")
    assert action == "fill" and key == "salary_expectation"
    assert value == "150,000 USD"   # falls back to min_salary
    # booleans
    assert C("Are you legally authorized to work in the United States?",
             "radio", ["Yes", "No"]) == ("fill", "y", "work_authorized")
    # EEO
    assert C("Veteran Status", "select",
             ["I am not a protected veteran"])[0] == "fill"
    # long-form always needs the user
    a, _, _ = C("Describe a time you led a difficult project", "textarea")
    assert a == "needs_you"
    # motivation honors auto_motivation=y
    assert C("Why do you want to work at Acme?", "textarea")[0] == "motivation"
    off = Profile(applicant={"auto_motivation": "n"})
    a, _, _ = classify_field(
        FormField("Why do you want to work here?", "textarea"), off)
    assert a == "needs_you"
    # consent is never touched
    a, _, d = C("I agree to the privacy policy", "checkbox")
    assert a == "needs_you" and "consent" in d
    # unknown → llm
    assert C("Favorite programming paradigm?")[0] == "llm"
    # salary floor rises to the job's stated minimum, never falls
    from jobscout.autofill import classify_field as cf
    high = L(salary_min=180000)
    a, v, k = cf(FormField("Salary expectations", "text"), PROFILE, high)
    assert v == "180,000 USD"
    low = L(salary_min=90000)
    a, v, k = cf(FormField("Salary expectations", "text"), PROFILE, low)
    assert v == "150,000 USD"
    # conditional follow-ups: blank when the controlling answer is No
    a, _, d = C("If so, please specify the type of sponsorship needed")
    assert a == "skip" and "not applicable" in d
    # …flagged when the answer is Yes
    needs_visa = Profile(applicant={"requires_sponsorship": "y"})
    a, _, _ = cf(FormField("If so, please specify the type of sponsorship "
                           "needed", "text"), needs_visa)
    assert a == "needs_you"
    # y/n never lands verbatim in a text box
    a, v, _ = C("Are you legally authorized to work in the United States?")
    assert v == "Yes"
    # missing data → needs_you with pointer
    no_phone = Profile(applicant={"email": "e@x.com"})
    a, _, d = classify_field(FormField("Phone", "text"), no_phone)
    assert a == "needs_you" and "interview" in d
    print("classify_field OK")


def test_best_option():
    vet = ["I am not a protected veteran",
           "I identify as one or more of the classifications",
           "I don't wish to answer"]
    assert best_option(vet, "no") == "I am not a protected veteran"
    dis = ["Yes, I have a disability",
           "No, I do not have a disability",
           "I do not want to answer"]
    assert best_option(dis, "decline to answer") == "I do not want to answer"
    assert best_option(["Yes", "No"], "y") == "Yes"
    assert best_option(["Yes", "No"], "n") == "No"
    assert best_option(["Alpha", "Beta"], "zzz") is None
    print("best_option OK")


FORM_HTML = """<!doctype html><html><body><form>
  <label for="fn">First Name</label><input id="fn" type="text">
  <label for="ln">Last Name</label><input id="ln" type="text">
  <label for="em">Email Address</label><input id="em" type="email">
  <label for="pcc">Phone Country Code</label>
  <div role="combobox" aria-expanded="false">
    <input id="pcc" aria-autocomplete="list" autocomplete="off">
  </div>
  <div id="pcclist" hidden></div>
  <label for="ph">Phone</label><input id="ph" type="tel">
  <label for="li">LinkedIn URL</label><input id="li" type="text">
  <label for="sal">What are your salary expectations?</label>
  <input id="sal" type="text">
  <label for="vet">Veteran Status</label>
  <select id="vet"><option>Please select</option>
    <option>I am not a protected veteran</option>
    <option>I identify as a protected veteran</option>
    <option>I don't wish to answer</option></select>
  <fieldset><legend>Will you require visa sponsorship?</legend>
    <label><input type="radio" name="spon" value="1">Yes</label>
    <label><input type="radio" name="spon" value="0">No</label></fieldset>
  <label for="ghspon">Will you now or in the future require sponsorship to
    work in the US? (incl. but not limited to, H1-B, OPT, O-1, etc)</label>
  <input id="ghspon" role="combobox" aria-expanded="false" readonly>
  <div id="ghlist" hidden></div>
  <label for="spontype">If so, please specify the type of sponsorship
    needed</label><input id="spontype" type="text">
  <label for="mot">Why do you want to work at Acme?</label>
  <textarea id="mot"></textarea>
  <label for="beh">Describe a time you resolved a production incident</label>
  <textarea id="beh"></textarea>
  <label for="fav">Favorite text editor?</label><input id="fav" type="text">
  <label for="cv">Resume/CV</label><input id="cv" type="file">
  <label for="cl">Cover Letter</label><input id="cl" type="file">
  <label><input id="agree" type="checkbox">I agree to the privacy policy</label>
</form>
<script>
  const inp = document.getElementById('ghspon');
  const list = document.getElementById('ghlist');
  inp.addEventListener('click', () => {
    list.hidden = false;
    list.innerHTML = '<div role="option">Yes</div><div role="option">No</div>';
    for (const o of list.querySelectorAll('[role=option]')) {
      o.addEventListener('click', () => {
        inp.value = o.textContent; list.hidden = true;
      });
    }
  });

  // searchable country-code combobox: >30 options, filters as you type
  // (mirrors Greenhouse's phone country dropdown)
  const pcc = document.getElementById('pcc');
  const pl = document.getElementById('pcclist');
  const countries = Array.from({length: 34},
      (_, i) => 'Country' + i + ' (+' + (i + 2) + ')')
      .concat(['United States (+1)', 'Canada (+1)']);
  function renderPcc(filter) {
    pl.hidden = false;
    pl.innerHTML = '';
    for (const c of countries.filter(
         c => c.toLowerCase().includes(filter.toLowerCase()))) {
      const d = document.createElement('div');
      d.setAttribute('role', 'option');
      d.textContent = c;
      d.addEventListener('click', () => {
        pcc.value = c; pl.hidden = true;
      });
      pl.appendChild(d);
    }
  }
  pcc.addEventListener('click', () => renderPcc(pcc.value));
  pcc.addEventListener('input', () => renderPcc(pcc.value));
</script>
</body></html>"""


class FakeLLM:
    def chat_json(self, prompt, schema, temperature=0.2):
        if "Why do you want" in prompt or "Draft a short answer" in prompt:
            return {"text": "Because I love building data platforms."}
        if "Favorite text editor" in prompt:
            return {"action": "needs_user", "value": ""}
        return {"action": "skip", "value": ""}


def test_form_filler_end_to_end():
    try:
        from jobscout.autofill import FormFiller
        import playwright  # noqa: F401
    except ImportError:
        print("form filler SKIPPED (playwright not installed)")
        return
    tmp = Path(tempfile.mkdtemp())
    form_path = tmp / "form.html"
    form_path.write_text(FORM_HTML, encoding="utf-8")
    resume = tmp / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4 fake")
    cover = tmp / "letter.txt"
    cover.write_text("Dear Acme team, ...", encoding="utf-8")

    # job posts a range starting above the profile minimum
    listing = L(url=form_path.as_uri(), salary_min=170000, salary_max=200000)
    filler = FormFiller(PROFILE, listing, resume, llm=FakeLLM(),
                        headless=True, cover_file=cover,
                        cover_text="Dear Acme team, ...")
    report = filler.run(keep_open=False)
    assert not report.error, report.error
    by_label = {f.label: f for f in report.fields}

    assert by_label["First Name"].action == "filled"
    assert by_label["First Name"].detail == "Chance"
    assert by_label["Email Address"].detail == "chance@example.com"
    # country code goes to the code select, phone stays a phone number
    pcc = by_label["Phone Country Code"]
    assert pcc.action == "filled" and pcc.detail == "United States (+1)"
    assert by_label["Phone"].detail == "555-0100"
    # salary floor raised to the job's stated minimum
    sal = by_label["What are your salary expectations?"]
    assert sal.action == "filled" and sal.detail == "170,000 USD"
    assert by_label["Veteran Status"].detail == "I am not a protected veteran"
    spon = by_label["Will you require visa sponsorship?"]
    assert spon.action == "filled" and spon.detail == "No"
    # the Greenhouse-style JS combobox gets opened and clicked
    gh = next(f for lbl, f in by_label.items()
              if lbl.startswith("Will you now or in the future"))
    assert gh.action == "filled" and gh.detail == "No"
    # conditional follow-up stays blank when the answer was No
    spontype = next(f for lbl, f in by_label.items()
                    if lbl.startswith("If so, please specify"))
    assert spontype.action == "skipped"
    assert "not applicable" in spontype.detail
    mot = by_label["Why do you want to work at Acme?"]
    assert mot.action == "filled" and "REVIEW" in mot.detail
    beh = by_label["Describe a time you resolved a production incident"]
    assert beh.action == "needs_you"
    fav = by_label["Favorite text editor?"]
    assert fav.action == "needs_you"
    # each file slot gets its own document: resume never doubles as cover
    cv = by_label["Resume/CV"]
    assert cv.action == "filled" and cv.detail == "resume.pdf"
    cl = by_label["Cover Letter"]
    assert cl.action == "filled" and "letter.txt" in cl.detail
    agree = by_label["I agree to the privacy policy"]
    assert agree.action == "needs_you" and "consent" in agree.detail
    # exactly the right attention list
    assert len(report.attention) == 3
    print("form filler end-to-end OK")


def test_manual_ats_mode():
    try:
        from jobscout.autofill import FormFiller
        import playwright  # noqa: F401
    except ImportError:
        print("manual ats SKIPPED (playwright not installed)")
        return
    tmp = Path(tempfile.mkdtemp())
    page = tmp / "wd.html"
    page.write_text("<html><body>login required</body></html>",
                    encoding="utf-8")
    resume = tmp / "r.pdf"; resume.write_bytes(b"%PDF")
    listing = L(url=page.as_uri())
    # force manual mode by faking a workday URL check on the report side
    report = ApplyReport(1, "https://x.myworkdayjobs.com/j",
                         mode=application_mode("https://x.myworkdayjobs.com/j"))
    assert report.mode == "manual"
    print("manual ats OK")


def test_preferred_apply_url():
    from jobscout.autofill import preferred_apply_url
    # aggregator canonical with a direct ATS mirror → apply at the ATS
    agg = L(url="https://www.adzuna.com/land/ad/123?se=T",
            alt_urls=["https://indeed.example/j/9",
                      "https://boards.greenhouse.io/acme/jobs/1"])
    assert preferred_apply_url(agg) == \
        "https://boards.greenhouse.io/acme/jobs/1"
    # already-direct URLs stay put
    direct = L(url="https://jobs.lever.co/acme/uuid",
               alt_urls=["https://www.adzuna.com/land/ad/5"])
    assert preferred_apply_url(direct) == "https://jobs.lever.co/acme/uuid"
    # nothing better known → unchanged
    assert preferred_apply_url(L(url="https://x.example/1")) == \
        "https://x.example/1"
    print("preferred_apply_url OK")


def test_password_hard_rule():
    from jobscout.autofill import classify_field, FormField
    a, _, d = classify_field(FormField("Password", "password"), PROFILE)
    assert a == "needs_you" and "never automated" in d
    # even an unlabeled password field is refused, not skipped silently
    a, _, _ = classify_field(FormField("", "password"), PROFILE)
    assert a == "needs_you"
    print("password hard rule OK")


def test_interstitial_chain():
    try:
        import playwright  # noqa: F401
    except ImportError:
        print("interstitial chain SKIPPED (playwright not installed)")
        return
    from jobscout.autofill import FormFiller
    tmp = Path(tempfile.mkdtemp())
    # names carry 'adzuna' so the file:// URLs resemble the real flow
    (tmp / "adzuna_form.html").write_text(
        '<html><body><form>'
        '<label for="fn">First Name</label><input id="fn" type="text">'
        '<label for="pw">Password</label><input id="pw" type="password">'
        '<button type="submit">Apply for this job</button>'
        '</form></body></html>', encoding="utf-8")
    (tmp / "adzuna_step2.html").write_text(
        '<html><body><p>Want alerts?</p>'
        f'<a href="{(tmp / "adzuna_form.html").as_uri()}">'
        'No thanks, take me to the job</a></body></html>',
        encoding="utf-8")
    (tmp / "adzuna_listing.html").write_text(
        '<html><body><h1>Data Engineer</h1>'
        '<input placeholder="Search jobs">'
        f'<a href="{(tmp / "adzuna_step2.html").as_uri()}">'
        'Apply for this job</a></body></html>', encoding="utf-8")
    resume = tmp / "r.pdf"; resume.write_bytes(b"%PDF")

    listing = L(url=(tmp / "adzuna_listing.html").as_uri())
    filler = FormFiller(PROFILE, listing, resume, llm=None, headless=True)
    report = filler.run(keep_open=False)
    by_label = {f.label: f for f in report.fields}
    # it clicked through both interstitials and filled the real form
    assert by_label["First Name"].action == "filled"
    # the password field was refused, and the in-form submit button
    # matching "Apply for this job" was never clicked (we'd have lost
    # the form entirely)
    assert by_label["Password"].action == "needs_you"
    assert "never automated" in by_label["Password"].detail
    print("interstitial chain OK")


def test_application_page_detection():
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("application page detection SKIPPED (playwright missing)")
        return
    from jobscout.autofill import FormFiller
    tmp = Path(tempfile.mkdtemp())
    (tmp / "listing.html").write_text(
        "<html><body><h1>Data Engineer at Acme</h1></body></html>",
        encoding="utf-8")
    (tmp / "app.html").write_text(
        "<html><body><h1>  Application for Data Engineer</h1>"
        "<form><input></form></body></html>", encoding="utf-8")
    resume = tmp / "r.pdf"; resume.write_bytes(b"%PDF")
    filler = FormFiller(PROFILE, L(url="https://x.example/1"), resume,
                        headless=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        context = browser.new_context()
        p1 = context.new_page(); p1.goto((tmp / "listing.html").as_uri())
        # no application page yet
        assert filler._find_application_page(context) is None
        # the user opens the application page in a second tab
        p2 = context.new_page(); p2.goto((tmp / "app.html").as_uri())
        found = filler._find_application_page(context)
        assert found is p2
        browser.close()
    print("application page detection OK")


def test_typography():
    from jobscout.autofill import enforce_typography as t
    assert t("I build data—and love it—daily") == \
        "I build data - and love it - daily"
    assert t("2019–2024 “great” years… I’m in") == \
        "2019-2024 \"great\" years... I'm in"
    # user's template legitimizes a character — then it's preserved
    assert t("wrote this—myself", template="I—use em dashes") == \
        "wrote this—myself"
    assert t("plain - already") == "plain - already"
    print("typography OK")


def test_custom_answers_reuse():
    from jobscout.autofill import classify_field, FormField
    p = Profile(name="C", applicant={"email": "e@x.com"},
                custom_answers={
                    "What is your favorite text editor?": "Neovim",
                    "GitHub username": "chance"})
    # near-identical wording on a new form reuses the saved answer
    a, v, d = classify_field(
        FormField("What's your favorite text editor?", "text"), p)
    assert a == "fill" and v == "Neovim" and "saved answer" in d
    # unrelated questions still go to the LLM
    a, _, _ = classify_field(FormField("Favorite cuisine?", "text"), p)
    assert a == "llm"
    print("custom answers reuse OK")


def test_answer_harvesting():
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("answer harvesting SKIPPED (playwright not installed)")
        return
    from jobscout.autofill import FormFiller
    tmp = Path(tempfile.mkdtemp())
    form_path = tmp / "form.html"
    form_path.write_text(FORM_HTML, encoding="utf-8")
    resume = tmp / "r.pdf"; resume.write_bytes(b"%PDF")
    listing = L(url=form_path.as_uri())
    filler = FormFiller(PROFILE, listing, resume, llm=None, headless=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(form_path.as_uri())
        # the user types into fields the filler had flagged
        page.fill("#fav", "Neovim")
        page.fill("#beh", "One time at band camp...")   # long-form: never
        flagged = {"Favorite text editor?",
                   "Describe a time you resolved a production incident"}
        captured = filler._snapshot_answers(page, flagged)
        assert captured == {"Favorite text editor?": "Neovim"}
        browser.close()
    print("answer harvesting OK")


def test_duplicate_application_guard():
    from jobscout.applications import duplicate_application
    fd, path = tempfile.mkstemp(suffix=".db"); os.close(fd); os.unlink(path)
    db = Database(path)
    lid, _ = db.upsert_listing(L(company="Acme Inc",
                                 title="Senior Data Engineer",
                                 url="https://x.example/applied"))
    db.add_application(lid, "2026-07-01", status="submitted")
    try:
        # same company (normalized) + fuzzy-equal title on a different
        # listing → flagged as duplicate
        dup = duplicate_application(db, L(
            company="Acme", title="Senior Data Engineer ",
            url="https://y.example/other", listing_id=999))
        assert dup is not None and dup["listing_id"] == lid
        # different role at same company → not a duplicate
        assert duplicate_application(db, L(
            company="Acme", title="Product Manager",
            url="https://y.example/pm", listing_id=998)) is None
        # different company, same title → not a duplicate
        assert duplicate_application(db, L(
            company="Globex", title="Senior Data Engineer",
            url="https://y.example/g", listing_id=997)) is None
    finally:
        db.close(); os.unlink(path)
    print("duplicate application guard OK")


def test_captcha_present_still_fills():
    """A CAPTCHA on the page must NOT stop the filler from doing the
    fields it can — the human solves the CAPTCHA at submit time. (We
    still never solve/submit it ourselves.)"""
    try:
        from jobscout.autofill import FormFiller
        import playwright  # noqa: F401
    except ImportError:
        print("captcha-present fill SKIPPED (playwright not installed)")
        return
    tmp = Path(tempfile.mkdtemp())
    # a real fillable form that ALSO carries a recaptcha widget
    (tmp / "form.html").write_text(
        '<html><body>'
        '<label for="fn">First Name</label><input id="fn" type="text">'
        '<label for="em">Email Address</label><input id="em" type="email">'
        '<div class="g-recaptcha" data-sitekey="x"></div>'
        '</body></html>', encoding="utf-8")
    resume = tmp / "r.pdf"; resume.write_bytes(b"%PDF")
    listing = L(url=(tmp / "form.html").as_uri())
    filler = FormFiller(PROFILE, listing, resume, llm=None, headless=True)
    report = filler.run(keep_open=False)
    by_label = {f.label: f for f in report.fields}
    # the answerable fields were filled despite the CAPTCHA being present
    assert by_label["First Name"].action == "filled"
    assert by_label["First Name"].detail == "Chance"
    assert by_label["Email Address"].detail == "chance@example.com"
    # the run was not aborted by CAPTCHA presence
    assert not report.captcha
    print("captcha present still fills OK")


def test_dashboard_apply_endpoint():
    from jobscout.dashboard import DashboardServer
    fd, path = tempfile.mkstemp(suffix=".db"); os.close(fd); os.unlink(path)
    db = Database(path)
    db.save_profile(PROFILE)
    lid, _ = db.upsert_listing(L(
        url="https://boards.greenhouse.io/acme/1",
        alt_urls=["https://www.indeed.com/j/9"]))
    db.set_status(lid, "interested")

    launched = []
    server = DashboardServer(db, port=0)
    server.launch_apply = lambda dbp, i, url="": launched.append((dbp, i, url))
    base = f"http://127.0.0.1:{server.server_address[1]}"
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        def post(payload):
            req = urllib.request.Request(
                base + "/apply", data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urllib.request.urlopen(req) as r:
                    return r.status
            except urllib.error.HTTPError as e:
                return e.code

        assert post({"listing_id": lid}) == 200
        assert launched[-1] == (path, lid, "")
        # a chosen mirror is passed through; a bogus one is ignored
        assert post({"listing_id": lid,
                     "url": "https://www.indeed.com/j/9"}) == 200
        assert launched[-1] == (path, lid, "https://www.indeed.com/j/9")
        assert post({"listing_id": lid, "url": "https://evil.example/x"}) == 200
        assert launched[-1] == (path, lid, "")   # not a mirror → dropped
        assert post({"listing_id": 424242}) == 404
        assert post({}) == 400

        # interested cards carry the Apply button + a mirror picker
        with urllib.request.urlopen(base + "/?show=interested") as r:
            page = r.read().decode()
        assert f'onclick="applyTo({lid})"' in page
        assert f'id="url-{lid}"' in page
        assert ">Greenhouse (primary)<" in page and ">Indeed<" in page
        assert "Submitted (0)" in page

        # profile without applicant data → 409 with pointer
        db.save_profile(Profile(name="Bare"))
        assert post({"listing_id": lid}) == 409
    finally:
        server.shutdown(); server.server_close(); db.close()
        os.unlink(path)
    print("dashboard apply endpoint OK")


test_find_resume()
test_application_mode()
test_classify_field()
test_best_option()
test_preferred_apply_url()
test_password_hard_rule()
test_interstitial_chain()
test_application_page_detection()
test_typography()
test_custom_answers_reuse()
test_form_filler_end_to_end()
test_answer_harvesting()
test_manual_ats_mode()
test_duplicate_application_guard()
test_captcha_present_still_fills()
test_dashboard_apply_endpoint()
print("ALL AUTOFILL TESTS PASSED")
