from abc import ABC, abstractmethod


class BaseDetector(ABC):

    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @abstractmethod
    def detect_faces(self, frame, gray=None):
        pass

    @abstractmethod
    def is_available(self) -> bool:
        pass
