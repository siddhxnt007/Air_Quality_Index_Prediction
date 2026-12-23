# AQI categories as per the Indian National Air Quality Index (CPCB)
CATEGORIES = [
    (50, "Good", "#2e9e4f"),
    (100, "Satisfactory", "#8bc34a"),
    (200, "Moderate", "#f2c200"),
    (300, "Poor", "#f28c28"),
    (400, "Very Poor", "#e0392b"),
    (float("inf"), "Severe", "#8b1a1a"),
]


def get_aqi_category(aqi):
    for limit, name, _ in CATEGORIES:
        if aqi <= limit:
            return name
    return "Severe"


def get_aqi_color(aqi):
    for limit, _, color in CATEGORIES:
        if aqi <= limit:
            return color
    return CATEGORIES[-1][2]


def get_recommendations(predicted_aqi, today_aqi, pm25):
    recommendations = []
    category = get_aqi_category(predicted_aqi)

    if category == "Good":
        recommendations.append("Air quality is good. Outdoor activities are safe.")
    elif category == "Satisfactory":
        recommendations.append(
            "Air quality is acceptable. Very sensitive people may feel "
            "minor breathing discomfort."
        )
    elif category == "Moderate":
        recommendations.append(
            "People with asthma, heart or lung disease should reduce "
            "long outdoor exertion."
        )
    elif category == "Poor":
        recommendations.append(
            "Avoid prolonged outdoor activity, especially children and elderly people."
        )
        recommendations.append("Wear an N95 mask when going outside.")
    elif category == "Very Poor":
        recommendations.append("Avoid outdoor physical activity.")
        recommendations.append("Keep windows closed and use an air purifier if available.")
        recommendations.append("Wear an N95 mask if you must go out.")
    else:
        recommendations.append("Health emergency: stay indoors as much as possible.")
        recommendations.append("Follow local health advisories and avoid all outdoor activity.")

    if pm25 > 60:
        recommendations.append(
            "PM2.5 is high today. Fine particles reach deep into the lungs, "
            "so avoid exercising outdoors."
        )

    change = predicted_aqi - today_aqi
    if change >= 20:
        recommendations.append(
            f"Air quality is expected to get worse tomorrow (about +{change:.0f} AQI). "
            "Plan outdoor work for today if possible."
        )
    elif change <= -20:
        recommendations.append(
            f"Air quality is expected to improve tomorrow (about {change:.0f} AQI)."
        )

    return recommendations
