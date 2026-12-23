# pg-wx-mcp

Forecast wind at 6800' MSL at noon for the Lookout Mountain paragliding launch (Golden, CO), from the HRRR and RRFS models. It answers over MCP for Claude and over plain HTTP for Siri. The day defaults to today, or tomorrow after sunset.

Data comes from [Open-Meteo](https://open-meteo.com/), whose free tier is for non-commercial use.

This is each model's free-air wind at that altitude. The models smooth out the hill, so it won't show thermals or upslope flow on launch. It is not a flyability check.

## Run it

```sh
uv sync
uv run python app.py
curl 'http://localhost:8787/pg-wx-mcp/wind'
```

With no `date`, `/pg-wx-mcp/wind` lists which days may be flyable, as far out as RRFS reaches. The verdict uses noon wind, taking the worse of the surface and 6800' winds: NE, E and SE are flyable, N and S are maybe, and SW, W, NW or anything over 20 mph sustained is not. If one model rules a day out and the other doesn't, it's a maybe. Gusts are read out but not judged.

With a `date`, it details that day instead. The reply opens with the day and an overall strength and direction from whichever model is windiest at 6800' (light under 7 mph, medium 7 to 15, strong over 15). "Gusty" is added when either model's surface gust is more than 7 mph above its surface wind. Then each model gives its surface wind and gust, followed by its 6800' wind, all in mph.

"Surface" is 10 m above the model's own ground. The models smooth the hill, so that is roughly 6000' in HRRR and 6400' in RRFS, well below launch.

The JSON and MCP replies add exact degrees, winds at 8,000', 10,000' and 12,000', and model run times.

The endpoint accepts `date` (`today`, `tomorrow` or `YYYY-MM-DD`) and `format=json`. HRRR reaches about two days out and RRFS about three.

Run the tests with `uv run pytest`.

## Connect Claude Code

With the server running:

```sh
claude mcp add --transport http pg-wx http://localhost:8787/pg-wx-mcp/mcp
```

Claude on the web and on phones connects from Anthropic's servers, so it needs a public HTTPS address and can't reach a laptop directly.

## Connect Siri

In the Shortcuts app, create a shortcut named "Launch wind" with two actions:

1. **Get Contents of URL**, set to the `/pg-wx-mcp/wind` address.
2. **Speak Text**, set to the contents of the URL.

Then say "Hey Siri, launch wind".

- On the Mac running the server, use `http://localhost:8787/pg-wx-mcp/wind`.
- On an iPhone on the same Wi-Fi, start the server with `PG_WX_HOST=0.0.0.0 uv run python app.py` and use `http://<mac-name>.local:8787/pg-wx-mcp/wind`. `scutil --get LocalHostName` prints the Mac's name. This lets anything on that network reach the server, so use it only on networks you trust.

## Settings

- `PG_WX_HOST`: listening address, default `127.0.0.1`.
- `PG_WX_PORT`: listening port, default `8787`.
- `PG_WX_ALLOWED_HOSTS`: comma-separated public hostnames allowed to reach the MCP endpoint, needed once it runs behind a real domain.
