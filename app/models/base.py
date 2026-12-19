from abc import ABC, abstractmethod


class BaseModel(ABC):

    @abstractmethod
    def load(self)->None:
        pass

    @abstractmethod
    def predict(self,text: str)->tuple[str,float]:
        pass

    @abstractmethod
    def unload(self)->None:
        pass

    def predict_batch(
        self, texts: list[str]
    ) -> list[tuple[str, float]]:
        return [self.predict(text) for text in texts]