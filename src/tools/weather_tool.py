"""src/tools/weather_tool.py — current weather from OpenWeatherMap."""

import logging

import requests
from langchain_core.tools import Tool

logger = logging.getLogger(__name__)

_API_URL = "https://api.openweathermap.org/data/2.5/weather"


def create_weather_tool(openweathermap_api_key: str) -> Tool:
    def get_weather(city: str) -> str:
        city = city.strip()
        if not city:
            return "ERROR: no city name provided."

        try:
            # params= URL-encodes the city ("São Paulo", "A&B") safely.
            resp = requests.get(
                _API_URL,
                params={"q": city, "appid": openweathermap_api_key, "units": "metric"},
                timeout=10,
            )
            if resp.status_code == 404:
                return f"ERROR: city '{city}' not found. Try adding a country code, e.g. 'Paris, FR'."
            if resp.status_code == 401:
                return "ERROR: weather service rejected the API key."
            resp.raise_for_status()

            data = resp.json()
            main = data["main"]
            description = data["weather"][0]["description"].capitalize()
            wind_kmh = data["wind"]["speed"] * 3.6  # m/s -> km/h
            name = data.get("name", city)
            country = data.get("sys", {}).get("country", "")
            location = f"{name}, {country}" if country else name

            return (
                f"Current weather in {location}: {main['temp']:.1f}°C "
                f"(feels like {main['feels_like']:.1f}°C), {description}, "
                f"humidity {main['humidity']}%, wind {wind_kmh:.1f} km/h"
            )

        except requests.exceptions.Timeout:
            return "ERROR: weather service timed out. Try again."
        except requests.exceptions.HTTPError as exc:
            # Only the status code: str(exc) would contain the URL, and the URL contains the key.
            return f"ERROR: weather service returned HTTP {exc.response.status_code}."
        except requests.exceptions.RequestException:
            logger.warning("Weather request failed", exc_info=False)
            return "ERROR: weather service unreachable."
        except (KeyError, IndexError, ValueError):
            return "ERROR: unexpected response from weather service."

    return Tool(
        name="get_weather",
        func=get_weather,
        description=(
            "Get the CURRENT weather (temperature, conditions, humidity, wind) for one city. "
            "Not for forecasts: use web_search for those. "
            "Input: a city name, e.g. 'London' or 'New York, US'."
        ),
    )