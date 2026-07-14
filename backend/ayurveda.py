"""
Ayurvedic + lifestyle suggestion engine for CardioSuraksha.

The engine maps each *risk driver* the model surfaces (blood pressure, glycemic,
cholesterol, adiposity, tobacco, resting heart rate, ...) plus optional lifestyle
inputs the user logs (sleep, stress, physical activity, diet, alcohol) to
classical Ayurvedic herbs/formulations, dietary (aahar) and lifestyle (vihar)
guidance, and yoga/pranayama.

IMPORTANT — this is educational, complementary guidance, NOT medical advice or a
substitute for a physician. Herb suggestions cite the traditional use and, where
available, a note on modern evidence, but nothing here should replace prescribed
treatment. Every payload carries a disclaimer; the caller must surface it.
"""

from typing import Dict, List

DISCLAIMER = (
    "This is an educational screening aid, not a medical diagnosis. Ayurvedic "
    "suggestions are complementary and traditional in nature. Do not start, stop, "
    "or change any medication or herb without consulting a qualified physician or "
    "registered Ayurvedic practitioner — some herbs interact with cardiac, blood-"
    "pressure, or blood-sugar medications."
)

# Each driver -> a card of guidance. `herbs` list entries carry a plain-language
# "helps_with", the traditional "usage", and an "evidence" note kept honest.
KNOWLEDGE: Dict[str, Dict] = {
    "blood_pressure": {
        "title": "Blood pressure",
        "why": "Elevated blood pressure is one of the largest contributors to "
               "cardiac risk (INTERHEART PAR ~18%). Ayurveda frames it as a "
               "Vata–Pitta aggravation affecting the rasa/rakta channels.",
        "herbs": [
            {"name": "Arjuna", "botanical": "Terminalia arjuna",
             "helps_with": "cardiac tonic; supports heart-muscle function and healthy BP",
             "usage": "arjuna bark powder or 'arjunarishta', typically after meals",
             "evidence": "small clinical trials suggest cardioprotective and mild BP-lowering effects"},
            {"name": "Ashwagandha", "botanical": "Withania somnifera",
             "helps_with": "reduces stress-driven BP elevation",
             "usage": "root powder with warm milk at night",
             "evidence": "RCTs show reduced cortisol and stress markers"},
            {"name": "Sarpagandha", "botanical": "Rauwolfia serpentina",
             "helps_with": "traditional antihypertensive (source of reserpine)",
             "usage": "PRACTITIONER-ONLY — potent; not for self-medication",
             "evidence": "pharmacologically active; requires medical supervision"},
        ],
        "diet": ["Reduce added salt and pickles/papad", "Add garlic and lauki (bottle gourd)",
                 "Potassium-rich foods: banana, coconut water, leafy greens"],
        "lifestyle": ["Consistent sleep and wake times", "Limit caffeine when readings are high"],
        "yoga": ["Anulom-Vilom (alternate-nostril breathing)", "Shavasana", "Bhramari pranayama"],
    },
    "cholesterol": {
        "title": "Cholesterol / lipids",
        "why": "Cholesterol (via ApoB/ApoA1) is INTERHEART's single strongest "
               "factor. In Ayurveda, dyslipidaemia relates to impaired meda dhatu "
               "and ama (metabolic residue).",
        "herbs": [
            {"name": "Guggul", "botanical": "Commiphora mukul",
             "helps_with": "supports healthy lipid metabolism",
             "usage": "standardised guggulipid; often as 'Medohar Guggulu'",
             "evidence": "guggulsterones studied for lipid-lowering; results mixed"},
            {"name": "Arjuna", "botanical": "Terminalia arjuna",
             "helps_with": "supports lipid profile and endothelial function",
             "usage": "bark powder",
             "evidence": "some trials show improved lipid markers"},
            {"name": "Garlic", "botanical": "Allium sativum (Lashuna)",
             "helps_with": "mild lipid- and BP-supporting effect",
             "usage": "raw or as a supplement",
             "evidence": "meta-analyses show modest LDL reduction"},
        ],
        "diet": ["Cut fried and ghee-heavy meals (a named local pattern)",
                 "Prefer whole grains, oats, barley (yava)",
                 "Include flaxseed and fenugreek"],
        "lifestyle": ["Daily brisk walk of 30+ minutes", "Avoid late-night heavy meals"],
        "yoga": ["Surya Namaskar", "Kapalbhati pranayama (if BP is controlled)"],
    },
    "glycemic": {
        "title": "Blood sugar / diabetes",
        "why": "Diabetes and high glucose sharply raise cardiac risk and are "
               "highly prevalent in Punjab. Ayurveda treats this under 'prameha'.",
        "herbs": [
            {"name": "Gurmar", "botanical": "Gymnema sylvestre",
             "helps_with": "supports healthy blood-sugar levels ('sugar destroyer')",
             "usage": "leaf powder/extract before meals",
             "evidence": "studied for glucose control; may enhance insulin action"},
            {"name": "Methi (Fenugreek)", "botanical": "Trigonella foenum-graecum",
             "helps_with": "slows carbohydrate absorption",
             "usage": "soaked seeds on an empty stomach",
             "evidence": "trials show improved fasting glucose and HbA1c"},
            {"name": "Karela (Bitter gourd)", "botanical": "Momordica charantia",
             "helps_with": "traditional hypoglycaemic",
             "usage": "juice or cooked",
             "evidence": "modest glucose-lowering in studies"},
            {"name": "Turmeric", "botanical": "Curcuma longa (Haridra)",
             "helps_with": "anti-inflammatory, supports metabolic health",
             "usage": "with black pepper for absorption",
             "evidence": "curcumin studied for insulin sensitivity"},
        ],
        "diet": ["Low-glycaemic grains: bajra, jowar, whole wheat",
                 "Avoid sugary drinks and refined flour (maida)",
                 "Fibre-rich vegetables with every meal"],
        "lifestyle": ["Post-meal 10-minute walk", "Weight management if BMI elevated"],
        "yoga": ["Mandukasana", "Ardha Matsyendrasana", "Kapalbhati (if appropriate)"],
    },
    "adiposity": {
        "title": "Weight / abdominal obesity",
        "why": "Asian Indians develop cardiac risk at lower BMI and with isolated "
               "abdominal fat. Ayurveda addresses this as 'medoroga'.",
        "herbs": [
            {"name": "Triphala", "botanical": "Amalaki + Bibhitaki + Haritaki",
             "helps_with": "digestion, metabolism, gentle detox",
             "usage": "powder with warm water at night",
             "evidence": "traditional; some studies on metabolic markers"},
            {"name": "Guggul (Medohar)", "botanical": "Commiphora mukul",
             "helps_with": "fat metabolism",
             "usage": "as 'Medohar Guggulu' formulation",
             "evidence": "studied for weight/lipid support"},
            {"name": "Vrikshamla", "botanical": "Garcinia cambica",
             "helps_with": "appetite and fat-metabolism support",
             "usage": "as directed",
             "evidence": "HCA studied for weight; effects modest"},
        ],
        "diet": ["Warm, freshly cooked meals; avoid cold/heavy leftovers",
                 "Largest meal at midday", "Honey + warm water in the morning"],
        "lifestyle": ["Daily movement; avoid daytime sleep (divaswapna)"],
        "yoga": ["Surya Namaskar", "Trikonasana", "Bhujangasana"],
    },
    "tobacco": {
        "title": "Tobacco use",
        "why": "Smoking (including bidi and smokeless khaini/gutka) is "
               "INTERHEART's #2 factor (PAR ~36%). Cessation is the single most "
               "powerful thing you can change.",
        "herbs": [
            {"name": "Tulsi", "botanical": "Ocimum sanctum (Holy Basil)",
             "helps_with": "eases cravings, supports lungs, adaptogenic",
             "usage": "chew fresh leaves or drink tulsi tea when a craving hits",
             "evidence": "adaptogenic effects studied; supportive, not curative"},
            {"name": "Yashtimadhu (Licorice)", "botanical": "Glycyrrhiza glabra",
             "helps_with": "soothes throat and oral craving substitute",
             "usage": "chew a small root stick",
             "evidence": "traditional cessation aid; avoid excess (raises BP)"},
            {"name": "Ashwagandha", "botanical": "Withania somnifera",
             "helps_with": "reduces withdrawal-related stress and anxiety",
             "usage": "root powder with milk",
             "evidence": "stress-reduction evidence"},
        ],
        "diet": ["Keep saunf/ajwain handy as an oral substitute",
                 "Vitamin-C rich fruits (amla) to counter oxidative stress"],
        "lifestyle": ["Set a quit date; ask your PHC about a cessation programme",
                      "Replace the smoking-break ritual with a short walk"],
        "yoga": ["Deep breathing / Anulom-Vilom to manage cravings", "Bhramari"],
    },
    "heart_rate": {
        "title": "Resting heart rate",
        "why": "An elevated resting heart rate is a secondary autonomic risk "
               "signal, often reflecting stress, deconditioning or stimulants.",
        "herbs": [
            {"name": "Arjuna", "botanical": "Terminalia arjuna",
             "helps_with": "cardiac tonic, supports rhythm and heart function",
             "usage": "bark powder / arjunarishta",
             "evidence": "cardioprotective effects studied"},
            {"name": "Brahmi", "botanical": "Bacopa monnieri",
             "helps_with": "calms the nervous system",
             "usage": "powder or ghrita",
             "evidence": "studied for anxiety and cognition"},
            {"name": "Jatamansi", "botanical": "Nardostachys jatamansi",
             "helps_with": "calming, supports autonomic balance",
             "usage": "as directed by a practitioner",
             "evidence": "traditional nervine"},
        ],
        "diet": ["Reduce caffeine and stimulant intake",
                 "Stay well hydrated"],
        "lifestyle": ["Build aerobic fitness gradually", "Prioritise sleep"],
        "yoga": ["Shavasana", "Bhramari pranayama", "Slow Nadi Shodhana"],
    },
    # ---- Lifestyle drivers from optional self-logged inputs ----
    "sleep": {
        "title": "Sleep",
        "why": "Poor or short sleep raises blood pressure, stress hormones and "
               "cardiac risk. Ayurveda considers restful sleep (nidra) one of the "
               "three pillars of health.",
        "herbs": [
            {"name": "Ashwagandha", "botanical": "Withania somnifera",
             "helps_with": "improves sleep quality, reduces night-time cortisol",
             "usage": "root powder with warm milk 1 hour before bed",
             "evidence": "RCTs show improved sleep onset and quality"},
            {"name": "Jatamansi", "botanical": "Nardostachys jatamansi",
             "helps_with": "natural sedative, calms an over-active mind",
             "usage": "as directed",
             "evidence": "traditional nervine; animal studies support sedation"},
            {"name": "Brahmi", "botanical": "Bacopa monnieri",
             "helps_with": "reduces anxiety that disturbs sleep",
             "usage": "powder in the evening",
             "evidence": "anxiolytic effects studied"},
            {"name": "Nutmeg (Jaiphal)", "botanical": "Myristica fragrans",
             "helps_with": "traditional sleep aid",
             "usage": "a pinch in warm milk at night",
             "evidence": "traditional; use only a small pinch"},
        ],
        "diet": ["Warm milk with a pinch of nutmeg/turmeric before bed",
                 "Avoid heavy or spicy dinners late at night", "Limit evening caffeine"],
        "lifestyle": ["Fixed sleep/wake schedule (dinacharya)",
                      "No screens for 30–60 min before bed",
                      "Warm foot massage (padabhyanga) with sesame oil"],
        "yoga": ["Shavasana", "Bhramari pranayama", "Yoga Nidra"],
    },
    "stress": {
        "title": "Psychosocial stress",
        "why": "Chronic stress has one of the highest 'soft' PARs (~33%) in "
               "INTERHEART. It raises BP, heart rate and drives unhealthy habits.",
        "herbs": [
            {"name": "Ashwagandha", "botanical": "Withania somnifera",
             "helps_with": "flagship adaptogen; lowers stress and cortisol",
             "usage": "root powder with milk, morning or night",
             "evidence": "multiple RCTs on stress and cortisol reduction"},
            {"name": "Brahmi", "botanical": "Bacopa monnieri",
             "helps_with": "calms the mind, supports focus",
             "usage": "powder or ghrita",
             "evidence": "anxiolytic and cognitive studies"},
            {"name": "Jatamansi", "botanical": "Nardostachys jatamansi",
             "helps_with": "grounding, calming nervine",
             "usage": "as directed",
             "evidence": "traditional"},
            {"name": "Shankhpushpi", "botanical": "Convolvulus pluricaulis",
             "helps_with": "mental calm and clarity",
             "usage": "syrup or powder",
             "evidence": "traditional nervine"},
        ],
        "diet": ["Warm, nourishing (sattvic) foods", "Herbal teas: tulsi, chamomile"],
        "lifestyle": ["Daily 10-minute meditation / dhyana",
                      "Abhyanga (self oil-massage)", "Time in nature"],
        "yoga": ["Anulom-Vilom", "Bhramari", "Meditation", "Shavasana"],
    },
    "physical_inactivity": {
        "title": "Physical activity",
        "why": "Low activity (mechanised farming lowered baseline activity in "
               "Punjab) raises risk; regular movement is strongly protective "
               "(PAR ~12%).",
        "herbs": [
            {"name": "Shatavari", "botanical": "Asparagus racemosus",
             "helps_with": "supports stamina and recovery",
             "usage": "powder with milk",
             "evidence": "traditional rasayana"},
            {"name": "Ashwagandha", "botanical": "Withania somnifera",
             "helps_with": "supports strength and energy",
             "usage": "root powder",
             "evidence": "studied for strength and recovery"},
        ],
        "diet": ["Adequate protein (dals, paneer) to support activity"],
        "lifestyle": ["Start with a daily 30-minute walk",
                      "Morning routine (dinacharya) with movement",
                      "Break up long sitting periods"],
        "yoga": ["Surya Namaskar", "Progressive asana practice", "Brisk walking"],
    },
    "diet_fried": {
        "title": "Diet — fried & fatty foods",
        "why": "A fried/ghee-rich dietary pattern (named in the local context) "
               "produces ama and burdens meda dhatu, worsening lipids and weight.",
        "herbs": [
            {"name": "Trikatu", "botanical": "Ginger + Black pepper + Long pepper",
             "helps_with": "kindles digestion (agni), reduces ama",
             "usage": "small pinch before meals",
             "evidence": "traditional digestive"},
            {"name": "Triphala", "botanical": "Amalaki + Bibhitaki + Haritaki",
             "helps_with": "digestion and gentle detox",
             "usage": "night, with warm water",
             "evidence": "traditional; some metabolic studies"},
        ],
        "diet": ["Shift frying to steaming, roasting or light sautéing",
                 "Cook fresh; avoid reheated oils", "Add digestive spices: jeera, ajwain"],
        "lifestyle": ["Eat the largest meal at midday when digestion is strongest"],
        "yoga": ["Vajrasana after meals", "Pavanamuktasana"],
    },
    "alcohol": {
        "title": "Alcohol",
        "why": "Alcohol has a complex (J-shaped) relationship with cardiac risk; "
               "heavy use is clearly harmful to the heart and liver.",
        "herbs": [
            {"name": "Kutki", "botanical": "Picrorhiza kurroa",
             "helps_with": "supports liver function",
             "usage": "practitioner-guided",
             "evidence": "hepatoprotective studies"},
            {"name": "Bhumyamalaki", "botanical": "Phyllanthus niruri",
             "helps_with": "liver support",
             "usage": "as directed",
             "evidence": "hepatoprotective research"},
        ],
        "diet": ["Hydrate well", "Amla and other antioxidant-rich foods"],
        "lifestyle": ["Reduce frequency and quantity; seek support for heavy use"],
        "yoga": ["Pranayama for craving control", "Meditation"],
    },
}

# Non-modifiable drivers: acknowledge, don't prescribe herbs, give framing.
NON_MODIFIABLE = {
    "age": {
        "title": "Age",
        "why": "Risk rises with age and cannot be changed — but it makes "
               "controlling the modifiable factors below more important, not less.",
        "note": "Screening from age 30 is deliberate: South-Asian first heart "
                "attacks occur 5–10 years earlier than in Western populations.",
    },
    "sex": {
        "title": "Sex",
        "why": "Male sex carries higher and earlier cardiac risk; women's risk "
               "rises after menopause.",
        "note": "A non-modifiable factor used only to contextualise your score.",
    },
}


def get_suggestions(active_drivers: List[str]) -> Dict:
    """Return structured Ayurvedic + lifestyle guidance for the active drivers.

    `active_drivers` is an ordered list of driver keys (most important first),
    typically produced by the model's per-feature contribution ranking plus any
    lifestyle flags from the user's self-logged data.
    """
    cards, context = [], []
    seen = set()
    for d in active_drivers:
        if d in seen:
            continue
        seen.add(d)
        if d in KNOWLEDGE:
            cards.append({"driver": d, **KNOWLEDGE[d]})
        elif d in NON_MODIFIABLE:
            context.append({"driver": d, **NON_MODIFIABLE[d]})
    return {"cards": cards, "context": context, "disclaimer": DISCLAIMER}
