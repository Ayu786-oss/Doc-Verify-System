import base64
import hashlib
import io
import re
import fitz  # PyMuPDF
import requests
from fastapi import FastAPI
from pydantic import BaseModel
from PIL import Image, ImageChops, ExifTags
import numpy as np
import cv2

app = FastAPI()

HARD_EDIT_BLACKLIST = [
    "photoshop", "illustrator", "canva", "gimp", "ilovepdf", "sejda",
    "pdfescape", "smallpdf", "coreldraw", "inkscape", "pixlr",
    "pdf2go", "sodapdf", "foxit phantom", "nitro pro", "wondershare",
    "snapseed", "picsart", "lightroom", "fotor", "remaker", "adobe express"
]

AI_SIGNATURES = [
    "midjourney", "dall-e", "dalle", "stable diffusion", "stablediffusion",
    "automatic1111", "comfyui", "invokeai", "firefly", "c2pa", "jumb",
    "trainedalgorithmicmedia", "imagen", "leonardo.ai", "playground ai",
    "flux", "ideogram", "bing image creator", "krea", "tensor.art"
]

INDIAN_BANKS_PROFILE = {
    "State Bank of India (SBI)": {"ifsc_prefix": "SBIN"},
    "HDFC Bank": {"ifsc_prefix": "HDFC"},
    "ICICI Bank": {"ifsc_prefix": "ICIC"},
    "Axis Bank": {"ifsc_prefix": "UTIB"},
    "Punjab National Bank (PNB)": {"ifsc_prefix": "PUNB"},
    "Bank of Baroda (BOB)": {"ifsc_prefix": "BARB"},
    "Kotak Mahindra Bank": {"ifsc_prefix": "KKBK"},
    "Canara Bank": {"ifsc_prefix": "CNRB"},
    "Union Bank of India": {"ifsc_prefix": "UBIN"},
    "IndusInd Bank": {"ifsc_prefix": "INDB"},
    "Yes Bank": {"ifsc_prefix": "YESB"},
    "IDFC FIRST Bank": {"ifsc_prefix": "IDFB"}
}

class DocPayload(BaseModel):
    fileName: str
    mimeType: str
    base64File: str
    password: str = ""
    mode: str = "bank"  # bank | hr | ai_photo | screenshot

@app.get("/")
def home():
    return {"status": "Authority-Grade Forensic Engine v11.0 Live"}

def compute_sha256(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()

def verify_ifsc_live(ifsc_code: str):
    """Razorpay free public API se IFSC cross-verify karta hai."""
    try:
        r = requests.get(f"https://ifsc.razorpay.com/{ifsc_code}", timeout=4)
        if r.status_code == 200:
            d = r.json()
            return {"valid": True, "bank": d.get("BANK"), "branch": d.get("BRANCH"), "city": d.get("CITY")}
        elif r.status_code == 404:
            return {"valid": False, "error": f"IFSC '{ifsc_code}' RBI/Razorpay directory me nahi mila."}
    except Exception:
        pass
    return {"valid": None}

def detect_clone_stamp_orb(image_bytes: bytes):
    """OpenCV ORB feature matching se copy-paste signatures/stamps check karta hai."""
    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return False, 0
        h, w = img.shape
        if max(h, w) > 900:
            scale = 900 / max(h, w)
            img = cv2.resize(img, (int(w * scale), int(h * scale)))

        orb = cv2.ORB_create(nfeatures=600)
        kp, des = orb.detectAndCompute(img, None)
        if des is None or len(kp) < 20:
            return False, 0

        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        matches = bf.knnMatch(des, des, k=3)
        suspicious_pairs = 0
        for m_list in matches:
            for m in m_list:
                if m.queryIdx == m.trainIdx:
                    continue
                if m.distance < 18:
                    p1 = np.array(kp[m.queryIdx].pt)
                    p2 = np.array(kp[m.trainIdx].pt)
                    dist = np.linalg.norm(p1 - p2)
                    # Alag-alag jagah par identical feature clusters (possible cloned sign/stamp)
                    if dist > 65:
                        suspicious_pairs += 1
        if suspicious_pairs >= 18:
            return True, suspicious_pairs
    except Exception:
        pass
    return False, 0

def _parse_amt(val):
    if not val:
        return None
    s = re.sub(r'[^\d.\-]', '', str(val).replace(',', ''))
    if not s or s in ['.', '-']:
        return None
    try:
        return float(s)
    except Exception:
        return None

def audit_bank_math(doc):
    """PyMuPDF find_tables() se Debit/Credit/Balance ledger reconciliation."""
    mismatches = []
    checked_rows = 0
    try:
        for pno in range(min(len(doc), 5)):  # RAM safe: max 5 pages
            page = doc.load_page(pno)
            tables = page.find_tables()
            if not tables or not tables.tables:
                continue
            for tbl in tables.tables:
                rows = tbl.extract()
                if not rows or len(rows) < 2:
                    continue
                prev_bal = None
                for r_idx, row in enumerate(rows):
                    nums = []
                    for cell in row[-3:]:  # Typically Debit, Credit, Balance
                        v = _parse_amt(cell)
                        if v is not None:
                            nums.append(v)
                    if len(nums) >= 2:
                        curr_bal = nums[-1]
                        if prev_bal is not None:
                            delta = nums[-2] if len(nums) == 2 else (nums[-2] - nums[-3] if len(nums) >= 3 else 0)
                            # Try both debit and credit possibilities
                            diff_add = abs((prev_bal + abs(nums[-2])) - curr_bal)
                            diff_sub = abs((prev_bal - abs(nums[-2])) - curr_bal)
                            if min(diff_add, diff_sub) > 1.5:
                                if len(nums) >= 3:
                                    d_c = abs((prev_bal + nums[-2] - nums[-3]) - curr_bal)
                                    d_d = abs((prev_bal - nums[-2] + nums[-3]) - curr_bal)
                                    if min(d_c, d_d) > 1.5:
                                        mismatches.append(f"Page {pno+1}, Row {r_idx+1}: Balance mismatch (Prev: {prev_bal:.2f}, Curr: {curr_bal:.2f})")
                                else:
                                    mismatches.append(f"Page {pno+1}, Row {r_idx+1}: Balance mismatch (Prev: {prev_bal:.2f}, Curr: {curr_bal:.2f})")
                            checked_rows += 1
                        prev_bal = curr_bal
    except Exception:
        pass
    return mismatches[:4], checked_rows

def decode_qr_codes(image_bytes: bytes):
    results = []
    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is not None:
            data, _, _ = cv2.QRCodeDetector().detectAndDecode(img)
            if data:
                results.append(data[:120])
    except Exception:
        pass
    return results

def generate_ela_heatmap(image_bytes: bytes):
    try:
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        pil_img.thumbnail((800, 800))
        buf = io.BytesIO()
        pil_img.save(buf, "JPEG", quality=90)
        buf.seek(0)
        diff = ImageChops.difference(pil_img, Image.open(buf))
        gray = np.mean(np.array(diff, dtype=np.float32), axis=2)
        amp = np.clip(gray * 12.0, 0, 255).astype(np.uint8)
        heatmap = cv2.applyColorMap(amp, cv2.COLORMAP_JET)
        _, enc = cv2.imencode(".jpg", heatmap, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        return "data:image/jpeg;base64," + base64.b64encode(enc).decode("utf-8")
    except Exception:
        return None

def convert_gps(coords, ref):
    try:
        d, m, s = float(coords[0]), float(coords[1]), float(coords[2])
        val = d + (m / 60.0) + (s / 3600.0)
        return round(-val if ref in ['S', 'W'] else val, 6)
    except Exception:
        return None

def extract_origin(file_bytes: bytes, is_pdf: bool, doc=None):
    origin = {
        "system_os": "Not Embedded",
        "author_user_id": "Not Embedded",
        "device_hardware": "Not Embedded",
        "gps_location": "No GPS Tags Embedded",
        "editing_software": "None Detected",
        "creation_timestamp": "Unknown",
        "modified_timestamp": "Unknown"
    }
    raw_text = file_bytes.decode('latin1', errors='ignore')
    win_u = re.findall(r'[C-Z]:\\Users\\([^\\/:*?"<>|\r\n]+)', raw_text, re.IGNORECASE)
    mac_u = re.findall(r'/Users/([^/:\r\n]+)', raw_text)
    emails = [e for e in re.findall(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', raw_text)
              if not any(x in e.lower() for x in ["adobe.com", "w3.org", "purl.org", "schemas", "bank", "support"])]

    traces = []
    if win_u:
        traces.append(f"Win User: {win_u[0]}")
        origin["system_os"] = "Microsoft Windows"
    if mac_u:
        traces.append(f"Mac User: {mac_u[0]}")
        origin["system_os"] = "Apple macOS"
    if emails:
        traces.append(f"ID: {emails[0]}")

    if origin["system_os"] == "Not Embedded":
        lr = raw_text.lower()
        if "windows" in lr or "microsoft" in lr: origin["system_os"] = "Windows Environment"
        elif "mac os" in lr or "quartz" in lr or "apple" in lr: origin["system_os"] = "macOS / iOS"
        elif "android" in lr: origin["system_os"] = "Android OS"
        elif "linux" in lr or "ubuntu" in lr: origin["system_os"] = "Linux Server"

    if is_pdf and doc is not None:
        m = doc.metadata or {}
        if (m.get("author") or "").strip():
            traces.insert(0, f"Author: {m.get('author').strip()}")
        origin["creation_timestamp"] = m.get("creationDate") or "Not Embedded"
        origin["modified_timestamp"] = m.get("modDate") or "Not Embedded"
        origin["editing_software"] = f"{m.get('creator') or ''} / {m.get('producer') or ''}".strip(" /") or "Unknown"
        origin["device_hardware"] = "Digital PDF Generator"
    else:
        try:
            exif = Image.open(io.BytesIO(file_bytes)).getexif()
            if exif:
                ed = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
                hw = f"{ed.get('Make','')} {ed.get('Model','')}".strip()
                if hw: origin["device_hardware"] = hw
                if ed.get("Software"): origin["editing_software"] = str(ed.get("Software"))
                origin["creation_timestamp"] = str(ed.get("DateTimeOriginal") or ed.get("DateTime") or "Unknown")
                origin["modified_timestamp"] = str(ed.get("DateTime") or "Unknown")
                gps = exif.get_ifd(0x8825)
                if gps:
                    gt = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps.items()}
                    lat = convert_gps(gt.get("GPSLatitude"), gt.get("GPSLatitudeRef"))
                    lon = convert_gps(gt.get("GPSLongitude"), gt.get("GPSLongitudeRef"))
                    if lat and lon:
                        origin["gps_location"] = f"{lat}, {lon}"
        except Exception:
            pass

    if traces:
        origin["author_user_id"] = " | ".join(list(dict.fromkeys(traces)))
    return origin

def audit_image_layers(image_bytes: bytes, mode: str):
    flags, notes, risk = [], [], 0
    is_analog_or_stripped = False
    raw_low = image_bytes.decode('latin1', errors='ignore').lower()

    for tool in HARD_EDIT_BLACKLIST:
        if tool in raw_low:
            flags.append(f"Confirmed Editor Signature: '{tool.upper()}' found in file binary.")
            risk += 65
            break

    if "xmpmm:history" in raw_low or "stevt:action" in raw_low:
        flags.append("Adobe XMP Edit Trail: Multiple editing sessions detected in metadata.")
        risk += 45

    if mode == "ai_photo":
        for sig in AI_SIGNATURES:
            if sig in raw_low:
                flags.append(f"AI Generator Footprint: '{sig.upper()}' / C2PA marker detected.")
                risk += 75
                break

    qr_data = decode_qr_codes(image_bytes)
    if qr_data:
        notes.append(f"QR Code Decoded: {qr_data[0]}")

    # ORB Clone-Stamp / Copy-Paste Check
    is_cloned, clone_pairs = detect_clone_stamp_orb(image_bytes)
    if is_cloned and mode != "screenshot":
        notes.append(f"ORB Clone Detection: {clone_pairs} identical repeating feature clusters detected (check stamps/signatures manually).")
        risk += 20

    try:
        pil_img = Image.open(io.BytesIO(image_bytes))
        w, h = pil_img.size
        exif = pil_img.getexif()

        if not exif or len(exif) == 0:
            is_analog_or_stripped = True
            notes.append("Metadata/EXIF stripped (typical for screenshots, WhatsApp forwards, or AI exports).")
            if mode == "ai_photo":
                risk += 18
        else:
            ed = {ExifTags.TAGS.get(k, k): str(v) for k, v in exif.items()}
            if "Make" in ed and "Model" in ed:
                notes.append(f"Camera Sensor EXIF Present: {ed['Make']} {ed['Model']}.")
                if mode == "ai_photo":
                    risk = max(0, risk - 25)

        if mode == "ai_photo" and (w, h) in [(1024, 1024), (512, 512), (1024, 1792), (1792, 1024), (896, 1152), (1152, 896)]:
            notes.append(f"Standard AI Generation Resolution detected ({w}x{h}px).")
            risk += 18

        rgb = pil_img.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, "JPEG", quality=90)
        buf.seek(0)
        diff_np = np.array(ImageChops.difference(rgb, Image.open(buf)), dtype=np.float32)

        bh, bw, _ = diff_np.shape
        block = 16 if mode == "screenshot" else 32
        means = [np.mean(diff_np[y:y+block, x:x+block]) for y in range(0, bh-block, block) for x in range(0, bw-block, block)]
        if len(means) > 15:
            arr = np.array(means)
            max_v, p95 = np.max(arr), np.percentile(arr, 95) + 1e-4
            if (max_v / p95) > 8.0 and max_v > 32.0:
                flags.append("Localized ELA Spike: Specific text/digit area re-compressed separately (Check Heatmap).")
                risk += 50

        cv_img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
        if cv_img is not None:
            if mode == "ai_photo":
                resized = cv2.resize(cv_img, (512, 512))
                lap_var = cv2.Laplacian(resized, cv2.CV_64F).var()
                noise_std = np.std(cv2.absdiff(resized, cv2.GaussianBlur(resized, (3, 3), 0)))
                if noise_std < 1.8 and lap_var < 150:
                    flags.append("Unnaturally Smooth Texture: Low micro-sensor grain (typical of AI diffusion renders).")
                    risk += 35
            else:
                blur = cv2.GaussianBlur(cv_img, (5, 5), 0)
                noise = cv2.absdiff(cv_img, blur)
                nh, nw = noise.shape
                stds = [np.std(noise[y:y+32, x:x+32]) for y in range(0, nh-32, 32) for x in range(0, nw-32, 32)
                        if np.mean(cv_img[y:y+32, x:x+32]) > 185]
                if len(stds) > 25:
                    n_arr = np.array(stds)
                    if np.median(n_arr) > 4.0 and np.percentile(n_arr, 2) < 0.15:
                        flags.append("Digital Whiteout Patch: Artificial smooth mask detected over grainy background.")
                        risk += 45

    except Exception:
        pass

    return list(set(flags)), list(set(notes)), min(risk, 100), is_analog_or_stripped

def audit_pdf_layers(file_bytes: bytes, password: str, mode: str):
    flags, notes, risk = [], [], 0
    raw_low = file_bytes.decode('latin1', errors='ignore').lower()

    for tool in HARD_EDIT_BLACKLIST:
        if tool in raw_low:
            flags.append(f"Confirmed Editor Signature: '{tool.upper()}' detected in PDF binary.")
            risk += 65
            break

    if "xmpmm:history" in raw_low or "stevt:action" in raw_low:
        flags.append("Adobe XMP Edit Trail: Multi-session edit log found.")
        risk += 45

    doc = fitz.open(stream=file_bytes, filetype="pdf")
    if doc.is_encrypted:
        if not password:
            return {"is_encrypted": True}
        if not doc.authenticate(password):
            return {"is_encrypted": True, "wrong_password": True}

    producer = ((doc.metadata or {}).get("producer") or "").lower()
    if "skia/pdf" in producer or "chrome" in producer:
        notes.append("Browser 'Print to PDF' detected (Skia/Chrome). Normal for web statements, verify source if needed.")

    eof_count = file_bytes.count(b"%%EOF")
    if eof_count == 2:
        notes.append("Single incremental save (common for digitally signed or linearized bank PDFs).")
        risk += 10
    elif eof_count > 2:
        flags.append(f"Multiple Revisions: PDF re-saved {eof_count - 1} times after initial creation.")
        risk += 35

    text_all, img_cnt, fonts = "", 0, []
    white_box_pages = []

    for pno in range(len(doc)):
        p = doc.load_page(pno)
        text_all += p.get_text() + " "
        img_cnt += len(p.get_images())
        fonts.extend([f[3] for f in p.get_fonts()])

        annots = list(p.annots() or [])
        susp = [a for a in annots if a.type[0] in [2, 3, 4, 5, 13]]
        if susp:
            flags.append(f"Page {pno+1}: Text/Shape Overlay annotation detected ({len(susp)} object(s)).")
            risk += 45

        try:
            drawings = p.get_drawings()
            white_rects = 0
            for d in drawings:
                fill, rect = d.get("fill"), d.get("rect")
                if fill and rect and len(fill) == 3:
                    if fill[0] > 0.96 and fill[1] > 0.96 and fill[2] > 0.96:
                        if 8 < rect.height < 40 and 15 < rect.width < 250:
                            white_rects += 1
            if white_rects >= 3:
                white_box_pages.append(pno + 1)
        except Exception:
            pass

        words = p.get_text("words")
        for i in range(len(words) - 1):
            w1, w2 = words[i], words[i+1]
            if w1[5] == w2[5] and w1[6] == w2[6] and (w2[0] - w1[2]) < -10.0 and len(w1[4]) > 2:
                flags.append(f"Page {pno+1}: Severe text overwrite between '{w1[4]}' and '{w2[4]}'.")
                risk += 45
                break

    if white_box_pages:
        flags.append(f"White-Box Cover Alert: Small white masking rectangle(s) detected on page(s) {white_box_pages[:5]}.")
        risk += 40

    is_analog = len(text_all.strip()) < 30 and img_cnt >= 1
    if is_analog:
        notes.append("Analog Scan / Image-Only PDF: Original text layer absent. Verify against issuer e-PDF or physical copy.")

    up = text_all.upper()
    if mode == "bank":
        ifsc_list = re.findall(r'\b[A-Z]{4}0[A-Z0-9]{6}\b', up)
        bank_name = "Commercial Bank"
        if ifsc_list:
            code = ifsc_list[0]
            for bn, d in INDIAN_BANKS_PROFILE.items():
                if d["ifsc_prefix"] == code[:4]:
                    bank_name = bn
                    break
            # Live IFSC Verification
            ifsc_info = verify_ifsc_live(code)
            if ifsc_info.get("valid") is True:
                notes.append(f"Live IFSC Verified: {ifsc_info['bank']} — {ifsc_info['branch']}, {ifsc_info['city']}")
            elif ifsc_info.get("valid") is False:
                flags.append(ifsc_info["error"])
                risk += 50

        # Bank Math Reconciliation
        if not is_analog:
            mismatches, checked = audit_bank_math(doc)
            if mismatches:
                flags.extend(mismatches)
                risk += 35
            elif checked > 0:
                notes.append(f"Ledger Math Check: {checked} transaction row(s) balanced cleanly.")

        cls = {"type": f"{bank_name} Statement", "authority": "RBI Regulated Bank", "identifier": f"IFSC: {ifsc_list[0]}" if ifsc_list else "Bank Ledger"}
    else:
        doc_kind = "HR / Employment Document"
        if "OFFER LETTER" in up or "OFFER OF EMPLOYMENT" in up: doc_kind = "Job Offer Letter"
        elif "PAYSLIP" in up or "SALARY SLIP" in up: doc_kind = "Salary Slip / Payslip"
        elif "EXPERIENCE" in up or "RELIEVING" in up: doc_kind = "Experience / Relieving Letter"
        cls = {"type": doc_kind, "authority": "Corporate / HR Issuer", "identifier": f"{len(doc)} Page(s) PDF"}

    return {"is_encrypted": False, "is_analog": is_analog, "doc": doc, "flags": flags, "notes": notes, "risk": min(risk, 100), "cls": cls, "fonts": fonts}

@app.post("/verify")
def verify_document(payload: DocPayload):
    file_bytes = base64.b64decode(payload.base64File)
    sha256_hash = compute_sha256(file_bytes)
    is_pdf = "pdf" in payload.mimeType.lower() or payload.fileName.lower().endswith(".pdf")

    flags, notes, risk = [], [], 0
    heatmap_b64 = None
    origin = {}
    forensics = {"sha256_hash": sha256_hash}
    cls = {"type": "General File", "authority": "Independent", "identifier": "Audited"}
    is_analog = False

    if is_pdf:
        res = audit_pdf_layers(file_bytes, payload.password, payload.mode)
        if res.get("is_encrypted"):
            return {"is_encrypted": True, "wrong_password": res.get("wrong_password", False), "fileName": payload.fileName}
        doc = res["doc"]
        origin = extract_origin(file_bytes, True, doc)
        flags, notes, risk, is_analog = res["flags"], res["notes"], res["risk"], res["is_analog"]
        cls = res["cls"]
        forensics["pdf_producer"] = (doc.metadata or {}).get("producer") or "Direct PDF Engine"
        forensics["page_count"] = len(doc)
        forensics["unique_fonts"] = ", ".join(list(set(res["fonts"]))[:3]) or "Native Fonts"
        if len(doc) > 0:
            p0_bytes = doc.load_page(0).get_pixmap(dpi=130).tobytes("jpeg")
            heatmap_b64 = generate_ela_heatmap(p0_bytes)
            qr = decode_qr_codes(p0_bytes)
            if qr:
                notes.append(f"QR Code Decoded (Page 1): {qr[0]}")
            is_cloned, clone_pairs = detect_clone_stamp_orb(p0_bytes)
            if is_cloned:
                notes.append(f"ORB Clone Detection (Page 1): {clone_pairs} repeating feature clusters (check stamps/signatures).")
    else:
        flags, notes, risk, is_analog = audit_image_layers(file_bytes, payload.mode)
        origin = extract_origin(file_bytes, False)
        heatmap_b64 = generate_ela_heatmap(file_bytes)
        forensics["pdf_producer"] = "Raster Image / Screenshot"
        forensics["page_count"] = 1
        forensics["unique_fonts"] = "Pixel Layer"
        cls = {
            "type": "AI vs Real Photo" if payload.mode == "ai_photo" else "Screenshot / Image Check",
            "authority": "Optical, EXIF & ELA Engine",
            "identifier": "Multi-Layer Pixel Scan"
        }

    if risk >= 65:
        tier = "HIGH_RISK"
        verdict = "HIGH RISK — STRONG TAMPERING / AI EVIDENCE"
    elif risk >= 26:
        tier = "MANUAL_REVIEW"
        verdict = "MANUAL REVIEW REQUIRED (INCONCLUSIVE)"
    elif is_analog and payload.mode != "ai_photo":
        tier = "ANALOG_SCAN"
        verdict = "ANALOG SCAN / SCREENSHOT — NO EDIT PROOF (VERIFY SOURCE)"
    else:
        tier = "LOW_RISK"
        verdict = "LOW RISK — NO TAMPERING INDICATORS FOUND"

    return {
        "is_encrypted": False,
        "fileName": payload.fileName,
        "verdict_tier": tier,
        "verdict": verdict,
        "risk_score": risk,
        "sha256_hash": sha256_hash,
        "heatmap_image": heatmap_b64,
        "classification": cls,
        "flags": list(set(flags)),
        "review_notes": list(set(notes)),
        "forensics": forensics,
        "origin": origin
    }