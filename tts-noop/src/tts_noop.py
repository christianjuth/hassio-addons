#!/usr/bin/env python3

import argparse
import asyncio
import logging
from functools import partial
from typing import List

from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.event import Event
from wyoming.info import Attribution, Describe, Info, TtsProgram, TtsVoice
from wyoming.server import AsyncEventHandler, AsyncServer
from wyoming.tts import Synthesize

_LOGGER = logging.getLogger(__name__)

# A speakerless satellite still needs a response here, or Assist treats the
# pipeline run as failed. A short burst of silence is cheaper and more
# reliable than round-tripping to a real TTS provider for audio nobody hears.
SAMPLE_RATE = 22050
SAMPLE_WIDTH = 2
CHANNELS = 1
SILENCE_SECONDS = 0.2
SILENCE_BYTES = bytes(int(SAMPLE_RATE * SILENCE_SECONDS) * SAMPLE_WIDTH * CHANNELS)


async def main() -> None:
    """Runs no-op TTS server."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--uri", required=True, help="unix:// or tcp://")
    parser.add_argument(
        "language",
        nargs="+",
        help="Language codes to advertise as supported",
    )
    parser.add_argument(
        "--debug", action="store_true", help="Print DEBUG messages to console"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)

    server = AsyncServer.from_uri(args.uri)
    _LOGGER.info("Ready")

    try:
        await server.run(partial(NoopEventHandler, args.language))
    except KeyboardInterrupt:
        pass


class NoopEventHandler(AsyncEventHandler):
    """Satisfies the Wyoming TTS protocol without performing any synthesis."""

    def __init__(self, languages: List[str], *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.languages = languages
        self._info_event = Info(
            tts=[
                TtsProgram(
                    name="tts-noop",
                    attribution=Attribution(
                        name="The Home Assistant Authors",
                        url="http://github.com/OHF-voice",
                    ),
                    installed=True,
                    description="No-op text-to-speech for speakerless satellites",
                    version="1.0.0",
                    voices=[
                        TtsVoice(
                            name="silence",
                            attribution=Attribution(
                                name="The Home Assistant Authors",
                                url="http://github.com/OHF-voice",
                            ),
                            installed=True,
                            languages=languages,
                            description="Discards text and returns silent audio",
                            version=None,
                        )
                    ],
                )
            ]
        ).event()

    async def handle_event(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            await self.write_event(self._info_event)
            return True

        if Synthesize.is_type(event.type):
            synthesize = Synthesize.from_event(event)
            _LOGGER.debug("Discarding text, returning silence: %s", synthesize.text)
            await self.write_event(
                AudioStart(
                    rate=SAMPLE_RATE, width=SAMPLE_WIDTH, channels=CHANNELS
                ).event()
            )
            await self.write_event(
                AudioChunk(
                    rate=SAMPLE_RATE,
                    width=SAMPLE_WIDTH,
                    channels=CHANNELS,
                    audio=SILENCE_BYTES,
                ).event()
            )
            await self.write_event(AudioStop().event())
            return True

        return True


if __name__ == "__main__":
    asyncio.run(main())
