import requests
from dataclasses import dataclass


@dataclass
class PatientParams:
    """Parameters for generating a dental conversation"""
    name: str
    age: int
    gender: str
    chief_complaint: str
    description_ability: int  # 1-10 scale of how well they can describe their symptoms
    last_visit_months_ago: int


def generate_dental_conversation(patient, model_name):
    """
    Generate a dental conversation using Ollama.

    Args:
        patient: PatientParams object with patient details
        model_name: Ollama model to use

    Returns:
        Generated conversation text
    """
    # Create examples of description levels
    description_ability_examples = {
        "Low (1-3)": [
            "My tooth hurts",
            "I have pain here (points)",
            "It feels bad when I eat cold things",
            "My mouth is sore"
        ],
        "Medium (4-7)": [
            "I've been having sharp pain in my upper right molar when I drink cold beverages",
            "My gums bleed when I brush, especially in the back",
            "This crown feels loose and sometimes food gets stuck under it",
            "I notice my teeth are sensitive to both hot and cold lately"
        ],
        "High (8-10)": [
            "I'm experiencing severe temperature sensitivity on tooth #18, especially with cold stimuli. The pain is sharp but subsides quickly when the stimulus is removed",
            "I've noticed receding gums around my lower incisors with increasing sensitivity at the cervical areas where the roots are becoming exposed",
            "My left TMJ has been clicking when I open wide and occasionally locks momentarily. I've also been waking up with soreness in my masseter muscles",
            "The composite restoration on my maxillary lateral incisor fractured two days ago. No sensitivity, but I can feel a sharp edge with my tongue"
        ]
    }

    # Determine which level of examples to include
    if patient.description_ability <= 3:
        example_level = "Low (1-3)"
    elif patient.description_ability <= 7:
        example_level = "Medium (4-7)"
    else:
        example_level = "High (8-10)"

    description_examples = "\n".join([f"  - \"{ex}\"" for ex in description_ability_examples[example_level]])

    # Define SOAP requirements
    soap_requirements = """
    - Subjective: patient's description of symptoms, onset and duration of symptoms, aggravating/relieving factors, pain characteristics (sharp/dull, constant/intermittent), impact on daily activities, patient's medical history, patient's dental history
    - Objective: visual examination findings, percussion test results, mobility assessment, radiographic findings, periodontal measurements, vitality testing results
    - Assessment: diagnosis/differential diagnoses, etiology/contributing factors, severity assessment, prognosis
    - Plan: treatment recommendations, referrals if needed, follow-up timeline, home care instructions, prescribed medications
    """

    # Build the prompt
    prompt = f"""
    You are a dental AI that generates realistic conversations between a dentist and a patient during a dental checkup or problem-focused visit. The conversation should feel natural and include both clinical discussion and casual conversation.

    # Patient Information:
    - Name: {patient.name}
    - Age: {patient.age}
    - Gender: {patient.gender}
    - Chief complaint: {patient.chief_complaint}
    - Description ability: {patient.description_ability}/10
    - Last dental visit: {patient.last_visit_months_ago} months ago

    # Description Ability Explanation:
    The patient's description ability ({patient.description_ability}/10) indicates how specifically and accurately they can describe their dental issues:
    - 1-3: Very basic, vague descriptions with limited dental vocabulary and awareness
    - 4-7: Moderate ability to describe symptoms with some specific details
    - 8-10: Highly articulate with detailed descriptions, possibly using proper dental terminology

    Examples of descriptions at level {example_level}:
    {description_examples}

    # Your task:
    1. Create a believable dental history for this patient
    2. Determine an appropriate diagnosis based on their chief complaint
    3. Determine realistic contributing factors to their condition
    4. Develop appropriate treatment recommendations
    5. Generate a natural conversation that covers all these elements

    # SOAP Elements to Include:
    {soap_requirements}

    # Personal Background Generation:
    - Create a believable background for the patient including:
      - Profession/occupation
      - Hobbies and interests
      - Family situation (married/single, children if any)
      - Current life events or stressors
      - Any other personal details that would naturally come up in conversation

    # Conversation Structure:
    1. Greeting and small talk
    2. Reason for visit/chief complaint
    3. History of present condition
    4. Examination (dentist describes what they're doing)
    5. Personal conversation during examination (hobbies, work, family, etc.)
    6. X-ray discussion (if needed)
    7. Discussion of findings
    8. Treatment recommendations and discussion
    9. Closing and follow-up plans

    Generate a realistic, natural-flowing conversation formatted as:

    Doctor: [dentist's dialogue]

    Patient: [patient's dialogue]

    Make sure the patient's ability to describe their dental issues accurately matches the specified description ability level ({patient.description_ability}/10). The conversation should be detailed enough to allow for a complete SOAP analysis afterward. Include natural personal conversation throughout the dialogue - the dentist should ask about the patient's life, work, family, etc., and the patient should share information that creates a well-rounded character.
    """

    # Send request to Ollama
    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": model_name,
                "prompt": prompt,
                "stream": False,
                "temperature": 0.7
            },
            timeout=120  # 2 minute timeout since conversations can be lengthy
        )
        response.raise_for_status()

        # Get the generated text
        result = response.json()
        return result.get("response", "Error: No response in result")

    except requests.exceptions.RequestException as e:
        return f"Error communicating with Ollama: {e}"