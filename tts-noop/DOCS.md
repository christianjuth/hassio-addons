# Home Assistant Add-on: tts-noop

Home Assistant add-on that satisfies the Assist pipeline's [text-to-speech](https://www.home-assistant.io/integrations/tts) requirement with silent audio, for satellites with no speaker.

Runs a [wyoming](https://github.com/OHF-Voice/wyoming/) text-to-speech (TTS) server that discards the text it's given and returns a short burst of silence instead of calling out to a real TTS provider. Useful when a voice satellite has no speaker: Assist pipelines currently require a configured TTS entity even if nothing will ever play the audio, which otherwise means a needless round-trip to a cloud TTS service (and a point of failure) for every command.

## Installation

Follow these steps to get the add-on installed on your system:

1. Navigate in your Home Assistant frontend to **Settings** -> **Add-ons** -> **Add-on store**.
2. Add the store https://github.com/rhasspy/hassio-addons
3. Find the "tts-noop" add-on and click it.
4. Click on the "INSTALL" button.

## How to use

The add-on will be automatically discovered by the Wyoming integration in Home Assistant. To finish the setup, click the following my button:

[![Open your Home Assistant instance and start setting up a new integration.](https://my.home-assistant.io/badges/config_flow_start.svg)](https://my.home-assistant.io/redirect/config_flow_start/?domain=wyoming)

Alternatively, you can install the Wyoming integration manually, see the
[Wyoming integration documentation](https://www.home-assistant.io/integrations/wyoming/)
for more information.

Then pick the new "tts-noop" entity as the text-to-speech engine for the Assist pipeline used by your speakerless satellite.

By default the add-on advertises support for `en`. If your pipeline uses a different language, set the `languages` option to the language codes your pipeline(s) use (separated by spaces) — the text is discarded either way, so this only controls which pipelines will accept tts-noop as a valid TTS engine.

## Support

Got questions?

You have several options to get them answered:

- The [Home Assistant Discord Chat Server][discord].
- The Home Assistant [Community Forum][forum].
- Join the [Reddit subreddit][reddit] in [/r/homeassistant][reddit]

In case you've found an bug, please [open an issue on our GitHub][issue].

[discord]: https://discord.gg/c5DvZ4e
[forum]: https://community.home-assistant.io
[issue]: https://github.com/home-assistant/addons/issues
[reddit]: https://reddit.com/r/homeassistant
[repository]: https://github.com/rhasspy/hassio-addons
