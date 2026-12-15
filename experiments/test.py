from arcmark_reproduction import ArcMark, ArcMarkConfig

config = ArcMarkConfig.from_yaml("configs/default.yaml")

watermarker = ArcMark(
    config=config,
    key=123456,
)

watermarker.add_message()

watermarker._encode()