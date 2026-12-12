"""Generates realistic multi-speaker field-sales benchmark audio (.wav & .m4a) + ground truth."""

from __future__ import annotations

import asyncio
import json
import subprocess
import tempfile
from pathlib import Path
import imageio_ffmpeg
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_AUDIO_DIR = PROJECT_ROOT / "data" / "sample_audio"
OUT_BENCH_DIR = PROJECT_ROOT / "data" / "benchmark_scripts"


SCENARIOS = [
    {
        "id": "visit_01_strong_pharma_en",
        "filename": "visit_01_strong_pharma_en.wav",
        "extra_m4a": "visit_01_strong_pharma_en.m4a",
        "language": "en",
        "rep_id": "REP-101",
        "rep_name": "Rahul Verma",
        "store_name": "City Care Pharmacy",
        "noise_snr_db": 26.0,
        "turns": [
            ("Sales Rep", "en-IN-PrabhatNeural", "Good morning sir, I am Rahul from Cipla. How has overall business and monthly prescription billing been this week?"),
            ("Retailer", "en-IN-NeerjaNeural", "Good morning Rahul. Business is steady and patient footfall is up about fifteen percent compared to last month."),
            ("Sales Rep", "en-IN-PrabhatNeural", "That is great to hear. Which therapeutic categories or products are seeing the strongest current demand right now?"),
            ("Retailer", "en-IN-NeerjaNeural", "Respiratory and cough syrup demand is very high because of the weather change. Azithro 500 tablets and Asthalin inhalers are moving fast."),
            ("Sales Rep", "en-IN-PrabhatNeural", "How is your current stock availability for Azithro 500 and Asthalin inhalers?"),
            ("Retailer", "en-IN-NeerjaNeural", "Azithro 500 is running low with only 6 strips left on the shelf, and Cofsils syrup is completely out of stock."),
            ("Sales Rep", "en-IN-PrabhatNeural", "Got it. Are our pricing and retail margins comfortable for your pharmacy, and how is product movement on the last batch?"),
            ("Retailer", "en-IN-NeerjaNeural", "Your margins are fair at twenty percent, and existing batches are turning over within two weeks with no near expiry stock."),
            ("Sales Rep", "en-IN-PrabhatNeural", "We also have a promotional trade scheme running this month if you want to check it out later. Is there any delivery or credit concern holding back your order?"),
            ("Retailer", "en-IN-NeerjaNeural", "Earlier distributor delivery was delayed by two days, which worried me slightly."),
            ("Sales Rep", "en-IN-PrabhatNeural", "I will talk to the stockist today so your invoice gets priority morning dispatch tomorrow. Shall we book a replenishment order of 30 strips of Azithro 500 and 20 bottles of Cofsils syrup?"),
            ("Retailer", "en-IN-NeerjaNeural", "Yes, please book 30 strips of Azithro 500 and 20 bottles of Cofsils syrup for tomorrow morning delivery."),
        ],
        "gold_entities": {
            "products": ["Cipla", "Azithro 500", "Asthalin", "Cofsils"],
            "competitors": [],
            "stock_signals": ["Azithro 500 low stock 6 strips", "Cofsils syrup out of stock"],
            "pricing_schemes": ["margins 20 percent", "promotional trade scheme"],
            "objections": ["distributor delivery delayed"],
            "commitments": ["priority morning dispatch tomorrow", "book 30 strips Azithro 500 and 20 bottles Cofsils syrup"],
        },
        "gold_checklist": {
            "business_performance": "covered_and_answered",
            "current_demand": "covered_and_answered",
            "stock_availability": "covered_and_answered",
            "competitor_activity": "missed_not_covered",
            "pricing_concerns": "covered_and_answered",
            "product_requirements": "missed_not_covered",
            "promotional_schemes": "discussed_but_incomplete",
            "product_movement": "covered_and_answered",
            "objections": "covered_and_answered",
            "order_replenishment": "covered_and_answered",
        },
    },
    {
        "id": "visit_02_gaps_objection_en",
        "filename": "visit_02_gaps_objection_en.m4a",
        "language": "en",
        "rep_id": "REP-102",
        "rep_name": "Sneha Nair",
        "store_name": "Sunrise Medicos",
        "noise_snr_db": 24.0,
        "turns": [
            ("Sales Rep", "en-IN-NeerjaNeural", "Hello sir, checking in from our team. How is the store footfall and business going?"),
            ("Retailer", "en-IN-PrabhatNeural", "Business is okay, though footfall is slightly slow on weekday mornings."),
            ("Sales Rep", "en-IN-NeerjaNeural", "Which competing brands are active in your pharmacy right now?"),
            ("Retailer", "en-IN-PrabhatNeural", "Mankind and Sun Pharma are pushing hard. Sun Pharma is offering an extra 5 percent margin on respiratory syrups."),
            ("Sales Rep", "en-IN-NeerjaNeural", "Understood. How is stock on Budecort Respules and Montair LC?"),
            ("Retailer", "en-IN-PrabhatNeural", "Montair LC is completely out of stock since yesterday, and Budecort Respules has only 4 boxes remaining."),
            ("Sales Rep", "en-IN-NeerjaNeural", "Are doctors asking for any new pack sizes?"),
            ("Retailer", "en-IN-PrabhatNeural", "Yes, doctors are prescribing sugar free cough syrup and pediatric Azithro drops."),
            ("Retailer", "en-IN-PrabhatNeural", "Honestly, my main objection is near expiry unsold stock from three months ago and credit terms. Nobody has settled the expiry return yet."),
            ("Sales Rep", "en-IN-NeerjaNeural", "Okay, I hear you on that. Let us catch up again next week when you have time."),
        ],
        "gold_entities": {
            "products": ["Budecort Respules", "Montair LC", "Azithro"],
            "competitors": ["Mankind", "Sun Pharma"],
            "stock_signals": ["Montair LC out of stock", "Budecort Respules 4 boxes"],
            "pricing_schemes": ["Sun Pharma extra 5 percent margin"],
            "objections": ["near expiry unsold stock and credit terms"],
            "commitments": [],
        },
        "gold_checklist": {
            "business_performance": "covered_and_answered",
            "current_demand": "missed_not_covered",
            "stock_availability": "covered_and_answered",
            "competitor_activity": "covered_and_answered",
            "pricing_concerns": "covered_and_answered",
            "product_requirements": "covered_and_answered",
            "promotional_schemes": "missed_not_covered",
            "product_movement": "covered_and_answered",
            "objections": "discussed_but_incomplete",
            "order_replenishment": "missed_not_covered",
        },
    },
    {
        "id": "visit_03_hinglish_code_switch",
        "filename": "visit_03_hinglish_code_switch.wav",
        "language": "hi",
        "rep_id": "REP-103",
        "rep_name": "Amit Sharma",
        "store_name": "Bharat Medical Store",
        "noise_snr_db": 25.0,
        "turns": [
            ("Sales Rep", "hi-IN-MadhurNeural", "Namaste sir, kaise hain? Store ka business aur monthly sales flow kaisa chal raha hai?"),
            ("Retailer", "hi-IN-SwaraNeural", "Namaste Amit. Business kaafi achha chal raha hai, fever aur cough syrup ki demand bahut high hai."),
            ("Sales Rep", "hi-IN-MadhurNeural", "Hamare Cofsils syrup aur Azithro 500 ka stock available hai kya?"),
            ("Retailer", "hi-IN-SwaraNeural", "Azithro 500 ka stock khatam hai, aur Cofsils ki sirf 5 bottles bachi hain."),
            ("Sales Rep", "hi-IN-MadhurNeural", "Competitor brands mein koi aur company extra offer ya scheme de rahi hai kya?"),
            ("Retailer", "hi-IN-SwaraNeural", "Haan, Alkem aur Mankind wale ten plus one scheme de rahe hain."),
            ("Sales Rep", "hi-IN-MadhurNeural", "Hamari bhi 10 plus 1 bonus scheme chal rahi hai is mahine, aur margin bhi 20 percent milta hai."),
            ("Retailer", "hi-IN-SwaraNeural", "Thik hai, mujhe 20 strips Azithro 500 aur 11 bottles Cofsils kal morning mein bhej do."),
        ],
        "gold_entities": {
            "products": ["Cofsils", "Azithro 500"],
            "competitors": ["Alkem", "Mankind"],
            "stock_signals": ["Azithro 500 out of stock", "Cofsils 5 bottles"],
            "pricing_schemes": ["10 plus 1 bonus scheme", "margin 20 percent"],
            "objections": [],
            "commitments": ["20 strips Azithro 500 and 11 bottles Cofsils tomorrow morning"],
        },
        "gold_checklist": {
            "business_performance": "covered_and_answered",
            "current_demand": "covered_and_answered",
            "stock_availability": "covered_and_answered",
            "competitor_activity": "covered_and_answered",
            "pricing_concerns": "covered_and_answered",
            "product_requirements": "missed_not_covered",
            "promotional_schemes": "covered_and_answered",
            "product_movement": "missed_not_covered",
            "objections": "missed_not_covered",
            "order_replenishment": "covered_and_answered",
        },
    },
    {
        "id": "visit_04_noisy_overlap_stress",
        "filename": "visit_04_noisy_overlap_stress.wav",
        "language": "en",
        "rep_id": "REP-101",
        "rep_name": "Rahul Verma",
        "store_name": "Janata Chemist Corner",
        "noise_snr_db": 18.0,
        "overlap_turn_indices": [3],  # Inject real simultaneous crosstalk + loud shop noise on turn 3
        "turns": [
            ("Sales Rep", "en-IN-PrabhatNeural", "Good afternoon sir. How is business performance in your store this month?"),
            ("Retailer", "en-IN-NeerjaNeural", "Afternoon Rahul. Sales are stable, respiratory demand is picking up."),
            ("Sales Rep", "en-IN-PrabhatNeural", "How many strips of Azithro 500 do you currently have in stock?"),
            ("Retailer", "en-IN-NeerjaNeural", "Wait one minute customer is paying bill and generator noise is loud outside."),
            ("Sales Rep", "en-IN-PrabhatNeural", "Okay no problem. Should we check active schemes and book an order of 15 boxes of Asthalin?"),
            ("Retailer", "en-IN-NeerjaNeural", "Yes please send 15 boxes of Asthalin tomorrow."),
        ],
        "gold_entities": {
            "products": ["Azithro 500", "Asthalin"],
            "competitors": [],
            "stock_signals": [],
            "pricing_schemes": ["active schemes"],
            "objections": [],
            "commitments": ["send 15 boxes of Asthalin tomorrow"],
        },
        "gold_checklist": {
            "business_performance": "covered_and_answered",
            "current_demand": "covered_and_answered",
            "stock_availability": "discussed_but_incomplete",
            "competitor_activity": "missed_not_covered",
            "pricing_concerns": "missed_not_covered",
            "product_requirements": "missed_not_covered",
            "promotional_schemes": "discussed_but_incomplete",
            "product_movement": "missed_not_covered",
            "objections": "missed_not_covered",
            "order_replenishment": "covered_and_answered",
        },
    },
    {
        "id": "visit_05_followup_improved_en",
        "filename": "visit_05_followup_improved_en.wav",
        "language": "en",
        "rep_id": "REP-101",
        "rep_name": "Rahul Verma",
        "store_name": "Apex Health Pharmacy",
        "noise_snr_db": 28.0,
        "turns": [
            ("Sales Rep", "en-IN-PrabhatNeural", "Good morning sir. How has overall monthly sales and business performance been this week?"),
            ("Retailer", "en-IN-NeerjaNeural", "Morning Rahul. Overall billing grew twenty percent thanks to high respiratory and antibiotic demand."),
            ("Sales Rep", "en-IN-PrabhatNeural", "Which competing brands are performing well in respiratory, and are they offering extra trade margins?"),
            ("Retailer", "en-IN-NeerjaNeural", "Alkem and Lupin are pushing inhalers, though patients still prefer Cipla Budecort and Asthalin."),
            ("Sales Rep", "en-IN-PrabhatNeural", "Great to hear. How is your stock availability and product movement on Budecort and Azithro 500?"),
            ("Retailer", "en-IN-NeerjaNeural", "Movement is fast with zero near expiry packs, though Azithro 500 is down to 5 strips."),
            ("Sales Rep", "en-IN-PrabhatNeural", "Are you comfortable with our PTR pricing and margins, and are doctors asking for any new pack sizes?"),
            ("Retailer", "en-IN-NeerjaNeural", "Pricing and margins are good. Doctors did ask for sugar free Cofsils syrup in a 100 ml pack."),
            ("Sales Rep", "en-IN-PrabhatNeural", "Noted on the 100 ml pack. Also we are running a 10 plus 1 bonus strip scheme on Azithro 500 this month. Any objections on credit or delivery?"),
            ("Retailer", "en-IN-NeerjaNeural", "No objections at all, delivery has been on time. Please book 30 strips of Azithro 500 under the 10 plus 1 scheme for tomorrow."),
        ],
        "gold_entities": {
            "products": ["Cipla", "Budecort", "Asthalin", "Azithro 500", "Cofsils"],
            "competitors": ["Alkem", "Lupin"],
            "stock_signals": ["Azithro 500 down to 5 strips"],
            "pricing_schemes": ["PTR pricing and margins", "10 plus 1 bonus strip scheme"],
            "objections": [],
            "commitments": ["book 30 strips of Azithro 500 tomorrow"],
        },
        "gold_checklist": {
            "business_performance": "covered_and_answered",
            "current_demand": "covered_and_answered",
            "stock_availability": "covered_and_answered",
            "competitor_activity": "covered_and_answered",
            "pricing_concerns": "covered_and_answered",
            "product_requirements": "covered_and_answered",
            "promotional_schemes": "covered_and_answered",
            "product_movement": "covered_and_answered",
            "objections": "covered_and_answered",
            "order_replenishment": "covered_and_answered",
        },
    },
]


async def _synthesize_turn(text: str, voice: str, out_mp3: Path, ffmpeg_exe: str) -> None:
    import edge_tts

    last_err: Exception | None = None
    for attempt in range(3):
        try:
            comm = edge_tts.Communicate(text=text, voice=voice)
            await asyncio.wait_for(comm.save(str(out_mp3)), timeout=18.0)
            if out_mp3.exists() and out_mp3.stat().st_size > 500:
                return
        except Exception as exc:
            last_err = exc
            await asyncio.sleep(0.5 * (attempt + 1))

    # Deterministic fallback via Windows System.Speech if edge-tts times out
    tmp_wav = out_mp3.with_suffix(".sapi.wav")
    safe_txt = text.replace("'", "''")
    ps_cmd = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$s.SetOutputToWaveFile('{tmp_wav}'); "
        f"$s.Speak('{safe_txt}'); "
        "$s.Dispose()"
    )
    res = subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], capture_output=True, text=True)
    if res.returncode == 0 and tmp_wav.exists():
        subprocess.run(
            [ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error", "-i", str(tmp_wav), str(out_mp3)],
            check=True,
        )
        return
    raise RuntimeError(f"Failed to synthesize TTS after retries: {last_err}")


def _probe_duration(ffmpeg_exe: str, audio_path: Path) -> float:
    import re
    proc = subprocess.run([ffmpeg_exe, "-hide_banner", "-i", str(audio_path)], capture_output=True, text=True)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr or "")
    if not m:
        return 0.0
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


def _mp3_to_16k_array(ffmpeg_exe: str, mp3_path: Path) -> np.ndarray:
    wav_path = mp3_path.with_suffix(".wav")
    subprocess.run(
        [ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error", "-i", str(mp3_path), "-ac", "1", "-ar", "16000", str(wav_path)],
        check=True,
    )
    samples, sr = sf.read(str(wav_path), dtype="float32")
    if sr != 16000:
        samples = resample_poly(samples, 16000, sr).astype(np.float32)
    return samples


async def generate_all(force: bool = False) -> None:
    OUT_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    OUT_BENCH_DIR.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    rng = np.random.default_rng(42)

    manifest = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for sc in SCENARIOS:
            out_path = OUT_AUDIO_DIR / sc["filename"]
            overlap_indices = set(sc.get("overlap_turn_indices", []))
            ref_lines = [
                "[unclear]" if idx in overlap_indices else text
                for idx, (_, _, text) in enumerate(sc["turns"])
            ]

            if not force and out_path.exists() and out_path.stat().st_size > 10000:
                dur_s = round(_probe_duration(ffmpeg_exe, out_path), 2)
                print(f"Reusing existing {out_path.name} ({dur_s:.1f}s)", flush=True)
                manifest.append(
                    {
                        "id": sc["id"],
                        "audio_path": str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                        "language": sc["language"],
                        "rep_id": sc["rep_id"],
                        "rep_name": sc["rep_name"],
                        "store_name": sc["store_name"],
                        "duration_s": dur_s,
                        "reference_transcript": " ".join(ref_lines),
                        "turns": [],
                        "gold_entities": sc["gold_entities"],
                        "gold_checklist": sc["gold_checklist"],
                    }
                )
                continue

            turn_arrays: list[np.ndarray] = []
            turn_meta: list[dict] = []
            cursor_s = 0.25
            turn_arrays.append(np.zeros(int(0.25 * 16000), dtype=np.float32))

            for idx, (speaker, voice, text) in enumerate(sc["turns"]):
                mp3 = tmp_dir / f"{sc['id']}_t{idx}.mp3"
                await _synthesize_turn(text, voice, mp3, ffmpeg_exe)
                arr = _mp3_to_16k_array(ffmpeg_exe, mp3)

                rms = float(np.sqrt(np.mean(arr ** 2) + 1e-9))
                arr = arr * (0.12 / rms)

                if idx in overlap_indices:
                    mp3_bg = tmp_dir / f"{sc['id']}_bg{idx}.mp3"
                    await _synthesize_turn(
                        "Excuse me sir can you give me two strips of paracetamol and check my change quickly please.",
                        "en-IN-PrabhatNeural",
                        mp3_bg,
                        ffmpeg_exe,
                    )
                    bg_arr = _mp3_to_16k_array(ffmpeg_exe, mp3_bg)
                    bg_rms = float(np.sqrt(np.mean(bg_arr ** 2) + 1e-9))
                    bg_arr = bg_arr * (0.14 / bg_rms)
                    min_len = min(len(arr), len(bg_arr))
                    mixed = arr[:min_len] + bg_arr[:min_len]
                    heavy_noise = rng.normal(0, 0.14, size=min_len).astype(np.float32)
                    arr = mixed + heavy_noise

                start_s = cursor_s
                end_s = cursor_s + len(arr) / 16000.0
                turn_meta.append(
                    {
                        "speaker": speaker,
                        "start_s": round(start_s, 2),
                        "end_s": round(end_s, 2),
                        "text": "[unclear]" if idx in overlap_indices else text,
                    }
                )
                turn_arrays.append(arr)
                pause_s = 0.45
                turn_arrays.append(np.zeros(int(pause_s * 16000), dtype=np.float32))
                cursor_s = end_s + pause_s

            full_audio = np.concatenate(turn_arrays)
            target_snr = float(sc.get("noise_snr_db", 26.0))
            sig_rms = float(np.sqrt(np.mean(full_audio ** 2) + 1e-9))
            noise_rms = sig_rms / (10.0 ** (target_snr / 20.0))
            ambient = rng.normal(0, noise_rms, size=len(full_audio)).astype(np.float32)
            full_audio = np.clip(full_audio + ambient, -0.95, 0.95)

            if out_path.suffix.lower() == ".wav":
                sf.write(str(out_path), full_audio, 16000, subtype="PCM_16")
            else:
                tmp_wav = tmp_dir / f"{sc['id']}_master.wav"
                sf.write(str(tmp_wav), full_audio, 16000, subtype="PCM_16")
                subprocess.run(
                    [ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error", "-i", str(tmp_wav), "-c:a", "aac", "-b:a", "96k", str(out_path)],
                    check=True,
                )

            if sc.get("extra_m4a"):
                m4a_path = OUT_AUDIO_DIR / sc["extra_m4a"]
                subprocess.run(
                    [ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error", "-i", str(out_path), "-c:a", "aac", "-b:a", "96k", str(m4a_path)],
                    check=True,
                )

            manifest.append(
                {
                    "id": sc["id"],
                    "audio_path": str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "language": sc["language"],
                    "rep_id": sc["rep_id"],
                    "rep_name": sc["rep_name"],
                    "store_name": sc["store_name"],
                    "duration_s": round(len(full_audio) / 16000.0, 2),
                    "reference_transcript": " ".join(ref_lines),
                    "turns": turn_meta,
                    "gold_entities": sc["gold_entities"],
                    "gold_checklist": sc["gold_checklist"],
                }
            )
            print(f"Generated {out_path.name} ({len(full_audio)/16000.0:.1f}s)", flush=True)

    manifest_path = OUT_BENCH_DIR / "benchmark_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote benchmark manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(generate_all())
