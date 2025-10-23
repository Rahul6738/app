#!/usr/bin/env python3
"""
email_guard.py
Prototype email spoofing + spam detector (single-file).
Usage:
    python email_guard.py example.eml

Outputs a small report with spoofing heuristics and spam probability.
"""

import sys
import re
from email import policy
from email.parser import BytesParser
from collections import defaultdict

# simple ML imports
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import numpy as np
import pickle
import os

# ---------- Simple training data (tiny) ----------
# Replace with a proper dataset later (Enron, SpamAssassin corpora, etc.)
SAMPLE_EMAILS = [
    # ham
    ("Hey Rahul, are we meeting at 4pm today? Let me know.", "ham"),
    ("Your invoice for the purchase is attached. Thank you for shopping.", "ham"),
    ("Team, please find the attached report and action items.", "ham"),
    # spam
    ("WIN a brand new iPhone now!!! Click here to claim your prize", "spam"),
    ("URGENT: Your account has been compromised. Verify now", "spam"),
    ("Lowest price on meds, no prescription required, buy now", "spam"),
]

VECTORIZER_PATH = ".email_guard_vectorizer.pkl"
MODEL_PATH = ".email_guard_model.pkl"

def train_small_model():
    texts = [t for t,_ in SAMPLE_EMAILS]
    labels = [1 if l=="spam" else 0 for _,l in SAMPLE_EMAILS]
    v = CountVectorizer(ngram_range=(1,2), stop_words='english')
    X = v.fit_transform(texts)
    m = MultinomialNB()
    m.fit(X, labels)
    # save for reuse
    with open(VECTORIZER_PATH, "wb") as f:
        pickle.dump(v, f)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(m, f)
    return v, m

def load_or_train():
    if os.path.exists(VECTORIZER_PATH) and os.path.exists(MODEL_PATH):
        with open(VECTORIZER_PATH, "rb") as f:
            v = pickle.load(f)
        with open(MODEL_PATH, "rb") as f:
            m = pickle.load(f)
        return v, m
    else:
        return train_small_model()

# ---------- Parsing helpers ----------
def get_first_header(msg, name):
    h = msg.get(name)
    return h.strip() if h else ""

def extract_email_address(s):
    # crude extraction of email address inside angle brackets or plain
    if not s: return ""
    m = re.search(r"<([^>]+)>", s)
    if m:
        return m.group(1).lower()
    # fallback: something like name@domain
    m2 = re.search(r"([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})", s)
    return m2.group(1).lower() if m2 else ""

def domain_of(address):
    if not address: return ""
    parts = address.split("@")
    return parts[1].lower() if len(parts)==2 else ""

def extract_received_ips(msg):
    # get all Received headers and attempt to pull IPv4 addresses
    rcv = msg.get_all("Received") or []
    ips = []
    for line in rcv:
        found = re.findall(r"\[?([0-9]+\.[0-9]+\.[0-9]+\.[0-9]+)\]?", line)
        ips.extend(found)
    return ips

# ---------- Spoofing heuristics ----------
def spoof_checks(msg):
    checks = []
    from_header = get_first_header(msg, "From")
    from_email = extract_email_address(from_header)
    from_domain = domain_of(from_email)
    return_path = get_first_header(msg, "Return-Path")
    return_path_email = extract_email_address(return_path) if return_path else ""
    sender = get_first_header(msg, "Sender")
    sender_email = extract_email_address(sender) if sender else ""
    dkim = bool(get_first_header(msg, "DKIM-Signature"))
    received_ips = extract_received_ips(msg)

    # heuristic 1: From domain vs Return-Path domain mismatch
    rp_domain = domain_of(return_path_email)
    if return_path_email and rp_domain and rp_domain != from_domain:
        checks.append( ("Return-Path mismatch",
                        True,
                        f"From domain '{from_domain}' != Return-Path domain '{rp_domain}'") )
    else:
        checks.append( ("Return-Path mismatch", False, "No mismatch detected") )

    # heuristic 2: Sender header present and different
    if sender_email and sender_email != from_email:
        checks.append( ("Sender header mismatch",
                        True,
                        f"Sender '{sender_email}' differs from From '{from_email}'") )
    else:
        checks.append( ("Sender header mismatch", False, "No mismatch or no Sender header") )

    # heuristic 3: display name looks like an email but header From address different
    display_email_in_from = False
    m = re.match(r'^\s*([^<]+)<', from_header or "")
    if m:
        display = m.group(1)
        if extract_email_address(display):
            display_email_in_from = True
    if display_email_in_from:
        checks.append( ("Display-name contains address",
                        True,
                        "Display name contains an email address (possible spoof technique)") )
    else:
        checks.append( ("Display-name contains address", False, "No suspicious display-name") )

    # heuristic 4: Missing DKIM
    if not dkim:
        checks.append( ("DKIM missing", True, "No DKIM-Signature header present") )
    else:
        checks.append( ("DKIM missing", False, "DKIM-Signature present") )

    # heuristic 5: Received chain IP suspiciousness: if sending IP not in domain's MX/known? (we can't DNS-check here)
    if received_ips:
        checks.append( ("Received IPs found", False, f"{len(received_ips)} IP(s) in Received headers: {received_ips}"))
        # label suspicious if many differing IPs or private IPs only
        private_ips = [ip for ip in received_ips if ip.startswith(("10.", "192.168.", "172."))]
        if private_ips and len(private_ips) >= len(received_ips):
            checks.append( ("All Received IPs private",
                            True,
                            f"All received IPs are private/local: {private_ips} (suspicious for internet mail)") )
    else:
        checks.append( ("Received IPs found", True, "No Received headers with IP found (suspicious)") )

    # overall score: count True as risk points
    risk_points = sum(1 for c in checks if c[1])
    return checks, risk_points

# ---------- Spam prediction ----------
def predict_spam(body_text, vectorizer, model):
    X = vectorizer.transform([body_text])
    prob_spam = float(model.predict_proba(X)[0][1])  # assuming label 1 == spam
    pred = model.predict(X)[0]
    return prob_spam, "spam" if pred==1 else "ham"

# ---------- Main ----------
def load_email(path):
    with open(path, "rb") as f:
        msg = BytesParser(policy=policy.default).parse(f)
    return msg

def get_body_text(msg):
    # prefer plain text
    if msg.is_multipart():
        parts = []
        for p in msg.walk():
            ctype = p.get_content_type()
            if ctype == "text/plain":
                try:
                    parts.append(p.get_content().strip())
                except:
                    pass
        return "\n\n".join(parts) if parts else (msg.get_body(preferencelist=("plain","html")).get_content() or "")
    else:
        return msg.get_content()

def explain_and_report(path):
    msg = load_email(path)
    subject = get_first_header(msg, "Subject")
    from_h = get_first_header(msg, "From")
    to_h = get_first_header(msg, "To")
    date_h = get_first_header(msg, "Date")
    body = get_body_text(msg) or ""
    checks, risk_points = spoof_checks(msg)
    v, m = load_or_train()
    spam_prob, spam_label = predict_spam(body, v, m)

    # print report
    print("="*60)
    print("EMAIL GUARD REPORT")
    print("="*60)
    print(f"File: {path}")
    print(f"Subject: {subject}")
    print(f"From: {from_h}")
    print(f"To: {to_h}")
    print(f"Date: {date_h}")
    print("-"*60)
    print("Spoofing heuristics:")
    for name,flag,msgx in checks:
        mark = "⚠️" if flag else "OK"
        print(f" - {name:30} {mark:3}   {msgx}")
    print(f"\nSpoof risk score: {risk_points} (higher = more suspicious)")
    print("-"*60)
    print("Spam detection (ML):")
    print(f" - Model spam probability: {spam_prob*100:.1f}%")
    print(f" - Model label: {spam_label}")
    print("-"*60)
    # basic combined verdict
    verdicts = []
    if risk_points >= 3:
        verdicts.append("POSSIBLE SPOOF (high risk heuristics)")
    elif risk_points == 2:
        verdicts.append("SUSPECT SPOOF (moderate)")
    else:
        verdicts.append("SPOOF RISK LOW")
    if spam_prob > 0.7:
        verdicts.append("LIKELY SPAM")
    elif spam_prob > 0.4:
        verdicts.append("POSSIBLE SPAM")
    else:
        verdicts.append("SPAM RISK LOW")
    print("Combined verdict: " + " / ".join(verdicts))
    print("="*60)
    # brief suggestions
    print("Suggested next actions:")
    if "POSSIBLE SPOOF" in verdicts[0] or "SUSPECT" in verdicts[0]:
        print(" - Do NOT click links or open attachments. Manually verify sender via other channel.")
        print(" - Consider checking SPF/DKIM/DMARC via DNS (not performed by this prototype).")
    if "LIKELY SPAM" in verdicts[1] or "POSSIBLE SPAM" in verdicts[1]:
        print(" - Treat as spam/phishing. Consider blocking sender or adding to spam filter.")
    print("="*60)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python email_guard.py <email_file.eml>")
        sys.exit(1)
    path = sys.argv[1]
    explain_and_report(path)
