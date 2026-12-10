"""Adapters for channel-specific ingress onto the shared message contract."""

from collections.abc import Mapping

from pydantic import JsonValue

from pipeline.DataModels import Channel

from .schemas import IncomingMessage


class ChannelGateway:
    def __init__(self, channel: Channel) -> None:
        self.channel = channel

    def normalize(self, payload: Mapping[str, JsonValue]) -> IncomingMessage:
        supplied_channel = payload.get("channel")
        if supplied_channel is not None and supplied_channel != self.channel.value:
            raise ValueError("Channel in the body does not match the channel endpoint")
        message = {key: value for key, value in payload.items() if key != "channel"}
        return IncomingMessage.model_validate({**message, "channel": self.channel})


CHANNEL_GATEWAYS = {channel: ChannelGateway(channel) for channel in Channel}
