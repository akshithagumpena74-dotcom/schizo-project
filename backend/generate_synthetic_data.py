"""
Synthetic Data Generator for Schizophrenia Severity Estimation
Run this script to generate fake but realistic transcripts + BPRS scores
Usage: python generate_synthetic_data.py
"""

import os
import csv
import random

# ── Sentence banks by severity level ──────────────────────────────────────────

MILD_SENTENCES = [
    "I've been feeling a bit tired lately but mostly okay.",
    "Sometimes I have trouble sleeping but it's not too bad.",
    "I went to the grocery store yesterday and bought some food.",
    "My family came to visit last weekend and we had a nice time.",
    "I've been trying to exercise more and eat healthier.",
    "Work has been a little stressful but I'm managing fine.",
    "I sometimes feel anxious in crowded places.",
    "I've been reading a lot of books recently.",
    "My mood has been mostly stable with some ups and downs.",
    "I feel a bit disconnected sometimes but generally okay.",
    "I talked to my doctor last week about my medication.",
    "I enjoy going for walks in the park near my house.",
    "Sometimes I forget things but nothing too serious.",
    "I've been watching TV and spending time with friends.",
    "I feel like I'm doing pretty well overall.",
]

MODERATE_SENTENCES = [
    "Sometimes I hear things that other people don't seem to hear.",
    "I feel like people are watching me when I go outside.",
    "My thoughts get confused and I lose track of what I was saying.",
    "I've been having trouble concentrating on simple tasks.",
    "Sometimes I feel like things around me aren't quite real.",
    "I don't always trust the people around me.",
    "I feel like someone is following me sometimes.",
    "My sleep has been very disturbed and I have strange dreams.",
    "I sometimes feel like my thoughts are being read by others.",
    "I get very anxious for no clear reason.",
    "I've been isolating myself from friends and family.",
    "Sometimes the TV seems to be talking directly to me.",
    "I feel like there are hidden messages meant for me.",
    "My emotions feel flat and I don't enjoy things I used to.",
    "I've been having trouble taking care of myself.",
    "The voices have been getting louder and harder to ignore.",
    "I feel like I'm being controlled by outside forces sometimes.",
]

SEVERE_SENTENCES = [
    "The voices are constant and they tell me terrible things.",
    "I know that the government is monitoring my every move.",
    "I can't tell what's real anymore, everything seems like a simulation.",
    "They are sending signals through the radio to control my thoughts.",
    "I haven't eaten in days because I think the food is poisoned.",
    "I see figures at night that disappear when I look directly at them.",
    "My thoughts are being broadcast to everyone around me.",
    "I can't leave the house because they are waiting outside for me.",
    "The voices told me to do things I don't want to do.",
    "I feel completely disconnected from my body.",
    "Everything I see has a hidden meaning that only I can understand.",
    "I believe I have a special mission that no one else understands.",
    "People are conspiring against me and I have proof.",
    "I haven't slept in days because I need to stay alert.",
    "The thoughts in my head don't feel like my own anymore.",
    "I've stopped taking my medication because it's part of the plan.",
    "I can hear my neighbors talking about me through the walls.",
    "Something has been implanted in my body to track me.",
]

INTERVIEWER_PROMPTS = [
    "Can you tell me how you've been feeling lately?",
    "How has your sleep been recently?",
    "Have you been spending time with family or friends?",
    "How are you managing your daily activities?",
    "Can you describe any unusual experiences you've had?",
    "How has your mood been over the past week?",
    "Are you still taking your medication as prescribed?",
    "How are things going at home?",
]

# ── Generate one transcript ────────────────────────────────────────────────────

def generate_transcript(severity_level: str, num_exchanges: int = 6) -> str:
    """
    Generate a fake interview transcript.
    severity_level: 'mild', 'moderate', or 'severe'
    """
    if severity_level == "mild":
        sentence_bank = MILD_SENTENCES
    elif severity_level == "moderate":
        sentence_bank = MODERATE_SENTENCES + MILD_SENTENCES[:5]
    else:
        sentence_bank = SEVERE_SENTENCES + MODERATE_SENTENCES[:5]

    lines = []
    for _ in range(num_exchanges):
        prompt = random.choice(INTERVIEWER_PROMPTS)
        lines.append(f"Interviewer: {prompt}")
        # Patient gives 2-4 sentences per response
        num_sentences = random.randint(2, 4)
        response_sentences = random.sample(sentence_bank, min(num_sentences, len(sentence_bank)))
        patient_response = " ".join(response_sentences)
        lines.append(f"Patient: {patient_response}")
        lines.append("")

    return "\n".join(lines)


def generate_bprs_score(severity_level: str) -> int:
    """Generate a realistic BPRS score for the given severity level."""
    if severity_level == "mild":
        return random.randint(18, 29)
    elif severity_level == "moderate":
        return random.randint(30, 49)
    else:
        return random.randint(50, 75)


# ── Main generator ─────────────────────────────────────────────────────────────

def generate_dataset(
    output_dir: str = "data/raw",
    num_subjects: int = 30,
    sessions_per_subject: int = 3
):
    transcripts_dir = os.path.join(output_dir, "transcripts")
    os.makedirs(transcripts_dir, exist_ok=True)

    labels = []
    subject_id = 1

    # Distribution: 40% mild, 35% moderate, 25% severe
    severity_distribution = (
        ["mild"] * 12 +
        ["moderate"] * 10 +
        ["severe"] * 8
    )
    random.shuffle(severity_distribution)

    for i, base_severity in enumerate(severity_distribution):
        subject_num = str(subject_id).zfill(2)

        for session in range(1, sessions_per_subject + 1):
            # Slightly vary severity across sessions for realism
            if base_severity == "mild":
                severity = random.choice(["mild", "mild", "moderate"])
            elif base_severity == "moderate":
                severity = random.choice(["mild", "moderate", "moderate", "severe"])
            else:
                severity = random.choice(["moderate", "severe", "severe"])

            file_name = f"subject_{subject_num}_session_{str(session).zfill(2)}.txt"
            transcript = generate_transcript(severity, num_exchanges=random.randint(5, 8))
            bprs_score = generate_bprs_score(severity)

            # Save transcript
            with open(os.path.join(transcripts_dir, file_name), "w", encoding="utf-8") as f:
                f.write(transcript)

            labels.append({
                "file_name": file_name,
                "subject_id": subject_num,
                "bprs_score": bprs_score,
                "severity_level": severity
            })

        subject_id += 1

    # Save labels CSV
    labels_path = os.path.join(output_dir, "labels.csv")
    with open(labels_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["file_name", "subject_id", "bprs_score", "severity_level"])
        writer.writeheader()
        writer.writerows(labels)

    print(f"✅ Generated {len(labels)} sessions for {num_subjects} subjects!")
    print(f"📁 Transcripts saved to: {transcripts_dir}")
    print(f"📊 Labels saved to: {labels_path}")
    print(f"\nScore distribution:")
    mild = sum(1 for l in labels if l['severity_level'] == 'mild')
    moderate = sum(1 for l in labels if l['severity_level'] == 'moderate')
    severe = sum(1 for l in labels if l['severity_level'] == 'severe')
    print(f"  Mild:     {mild} sessions")
    print(f"  Moderate: {moderate} sessions")
    print(f"  Severe:   {severe} sessions")


if __name__ == "__main__":
    generate_dataset()