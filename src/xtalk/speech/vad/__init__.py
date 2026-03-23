__all__ = []

# Moss TTS Realtime Local
try:
    print("loading SileroVAD")
    from .silero_vad import SileroVAD as SileroVAD
    print("SileroVAD loaded")

    __all__.append("SileroVAD")
except:
    print("Failed to import SileroVAD")
    pass
