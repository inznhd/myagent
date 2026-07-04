model :dict = {
    "provider": "deepseek",
    "name": "deepseek-v4-flash",
    "base_url": "https://api.deepseek.com/v1",
    "max_tokens": 4096,
    "temperature": 0.7,
    "streaming": True,
    "pricing": {
      "input_cache_hit": 0.02,
      "input_cache_miss": 1.0,
      "output": 2.0
    }
  }

safety = {
    "mode": "default",
    "whitelist": [],
    "blacklist": []
  }

session = {
    "max_context_tokens": 256000,
    "summarize_keep_messages": 20
  }

workspace = {
    "work_dir": ".",
    "memory_dir": "memory",
    "sessions_dir": "sessions"
  }