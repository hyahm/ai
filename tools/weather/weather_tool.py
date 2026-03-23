import requests
from typing import Optional, Dict, Any

class WeatherTool:
    """天气查询工具类"""
    
    def __init__(self):
        # 使用免费的 Open-Meteo API（无需 API Key）
        self.geocoding_url = "https://geocoding-api.open-meteo.com/v1/search"
        self.weather_url = "https://api.open-meteo.com/v1/forecast"
    
    def get_city_coordinates(self, city_name: str) -> Optional[Dict[str, float]]:
        """获取城市坐标"""
        try:
            params = {
                "name": city_name,
                "count": 1,
                "language": "zh",
                "format": "json"
            }
            response = requests.get(self.geocoding_url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            if "results" in data and len(data["results"]) > 0:
                result = data["results"][0]
                return {
                    "latitude": result["latitude"],
                    "longitude": result["longitude"],
                    "name": result["name"],
                    "country": result.get("country", "")
                }
            return None
        except Exception as e:
            print(f"获取城市坐标失败: {e}")
            return None
    
    def get_weather(self, city_name: str) -> str:
        """获取城市天气信息"""
        coords = self.get_city_coordinates(city_name)
        
        if not coords:
            return f"未找到城市：{city_name}"
        
        try:
            params = {
                "latitude": coords["latitude"],
                "longitude": coords["longitude"],
                "current": "temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m",
                "daily": "weather_code,temperature_2m_max,temperature_2m_min",
                "timezone": "auto"
            }
            response = requests.get(self.weather_url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            current = data["current"]
            daily = data["daily"]
            
            weather_desc = self._get_weather_description(current["weather_code"])
            
            result = f"""
🌍 {coords['name']}, {coords['country']}

📊 当前天气：
   温度：{current['temperature_2m']}°C
   湿度：{current['relative_humidity_2m']}%
   风速：{current['wind_speed_10m']} km/h
   天气：{weather_desc}

📅 今日预报：
   最高温：{daily['temperature_2m_max'][0]}°C
   最低温：{daily['temperature_2m_min'][0]}°C
            """.strip()
            
            return result
        except Exception as e:
            return f"获取天气信息失败: {e}"
    
    def _get_weather_description(self, code: int) -> str:
        """根据 WMO 天气代码返回天气描述"""
        weather_codes = {
            0: "晴朗",
            1: "大部分晴朗",
            2: "部分多云",
            3: "阴天",
            45: "雾",
            48: "雾凇",
            51: "毛毛雨",
            53: "中雨",
            55: "大雨",
            61: "小雨",
            63: "中雨",
            65: "大雨",
            71: "小雪",
            73: "中雪",
            75: "大雪",
            77: "雪粒",
            80: "阵雨",
            81: "中阵雨",
            82: "大阵雨",
            85: "小阵雪",
            86: "大阵雪",
            95: "雷暴",
            96: "雷暴伴冰雹",
            99: "强雷暴伴冰雹"
        }
        return weather_codes.get(code, "未知天气")

# 测试函数
if __name__ == "__main__":
    weather = WeatherTool()
    print(weather.get_weather("北京"))
    print("\n" + "="*50 + "\n")
    print(weather.get_weather("上海"))
    print("\n" + "="*50 + "\n")
    print(weather.get_weather("广州"))