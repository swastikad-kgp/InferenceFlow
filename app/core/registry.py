from app.models.base import BaseModel
from threading import RLock

class ModelRegistry:

    def __init__(self):
      self.models: dict[str, BaseModel] = {}
      self.loaded_models: set[str] = set()
      self.model_locks = {}

    def register(self, name: str, model: BaseModel) -> None:
       if name in self.models:
         raise ValueError(f"Model '{name}' already registered")

       self.models[name] = model
       self.model_locks[name] = RLock()
    
    def load(self, name: str) -> None:
        with self.get_lock(name):
         if name not in self.loaded_models:
            self.models[name].load()
            self.loaded_models.add(name)

    def get(self, name: str) -> BaseModel:
        with self.get_lock(name):
         if name not in self.loaded_models:
            self.load(name)

        return self.models[name]
    
    def unload(self, name: str) -> None:
        with self.get_lock(name):
         if name in self.loaded_models:
            self.models[name].unload()
            self.loaded_models.remove(name)

    def list_models(self)->list[str]:
        return list(self.models.keys())

    def is_loaded(self, name: str) -> bool:
        with self.get_lock(name):
         return name in self.loaded_models

    def get_lock(self, name: str):
     if name not in self.model_locks:
        raise KeyError(f"Model '{name}' not registered")

     return self.model_locks[name]