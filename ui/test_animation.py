import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ---------- 1) Build uniform animation dataframe from FastF1 telemetry ----------
def make_anim_df(tel: pd.DataFrame, hz: int = 12, max_frames: int = 450) -> pd.DataFrame:
    tel = tel.copy()
    tel = tel.sort_values("Time")  # ensure monotonic
    # If there are duplicate Time stamps (rare), keep the first to avoid interp glitches
    tel = tel.drop_duplicates(subset=["Time"])

    t_s = (tel["Time"] - tel["Time"].min()).dt.total_seconds()
    tel["t_s"] = t_s  # seconds since lap start


    cols = ['t_s','X','Y','Distance','Speed','Throttle','Brake','nGear']
    tel = tel[[c for c in cols if c in tel.columns]].sort_values('t_s')

    dt = 1.0 / float(hz)
    grid = np.arange(0.0, float(tel['t_s'].iloc[-1]), dt)
    if len(grid) > max_frames:
        stride = int(np.ceil(len(grid) / max_frames))
        grid = grid[::stride]

    def interp(col):
        if col not in tel.columns:
            return None
        return np.interp(grid, tel['t_s'].to_numpy(), tel[col].to_numpy(dtype=float))

    X = interp('X');        X = X if X is not None else np.full_like(grid, np.nan)
    Y = interp('Y');        Y = Y if Y is not None else np.full_like(grid, np.nan)
    D = interp('Distance'); D = D if D is not None else grid.copy()
    S = interp('Speed');    S = S if S is not None else np.zeros_like(grid)
    T = interp('Throttle'); T = T if T is not None else np.zeros_like(grid)

    out = pd.DataFrame({
        't_s': grid.astype('float32'),
        'X': X.astype('float32'),
        'Y': Y.astype('float32'),
        'Distance': D.astype('float32'),
        'Speed': S.astype('float32'),
        'Throttle': T.astype('float32'),
    })

    if 'Brake' in tel.columns:
        br = np.interp(grid, tel['t_s'].to_numpy(), tel['Brake'].to_numpy(dtype=float))
        if br.max() <= 1.0: br = br * 100.0
        out['Brake'] = br.astype('float32')

    if 'nGear' in tel.columns:
        ng = np.interp(grid, tel['t_s'].to_numpy(), tel['nGear'].to_numpy(dtype=float))
        out['nGear'] = np.round(ng).astype('float32')

    out['frame'] = np.arange(len(out), dtype=np.int32)
    return out

# ---------- 2) Build animation figure with frames ----------
def make_lap_figure(anim: pd.DataFrame, trail_len: int = 60, fps: int = 20, max_speed: float | None = None):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    X = anim['X'].to_numpy(); Y = anim['Y'].to_numpy()
    D = anim['Distance'].to_numpy(); S = anim['Speed'].to_numpy()
    T = anim['Throttle'].to_numpy() if 'Throttle' in anim else None
    G = anim['nGear'].to_numpy() if 'nGear' in anim else None
    n = len(anim)

    spd_max = float(max_speed) if max_speed else float(np.nanmax(S) * 1.05)

    fig = make_subplots(
        rows=3, cols=2, column_widths=[0.55, 0.45],
        specs=[[{"type":"xy"},{"type":"xy"}],[None,{"type":"xy"}],[None,{"type":"domain"}]],
        vertical_spacing=0.08
    )

    # Static track
    fig.add_trace(go.Scattergl(x=X, y=Y, mode='lines', line=dict(width=1), name='Track', hoverinfo='skip'), row=1, col=1)
    # Animated placeholders (no hover)
    fig.add_trace(go.Scattergl(x=[X[0]], y=[Y[0]], mode='markers', marker=dict(size=10), name='Car', hoverinfo='skip'), row=1, col=1)
    fig.add_trace(go.Scattergl(x=X[:1], y=Y[:1], mode='lines', name='Trail', hoverinfo='skip'), row=1, col=1)
    fig.update_yaxes(scaleanchor='x', scaleratio=1, row=1, col=1)

    # Static right-side lines
    fig.add_trace(go.Scattergl(x=D, y=S, mode='lines', name='Speed', hoverinfo='skip'), row=1, col=2)
    fig.add_trace(go.Scattergl(x=[D[0]], y=[S[0]], mode='markers', name='•', hoverinfo='skip'), row=1, col=2)
    if T is not None:
        fig.add_trace(go.Scattergl(x=D, y=T, mode='lines', name='Throttle', hoverinfo='skip'), row=2, col=2)
        fig.add_trace(go.Scattergl(x=[D[0]], y=[T[0]], mode='markers', name='•', hoverinfo='skip'), row=2, col=2)
    if G is not None:
        fig.add_trace(go.Scattergl(x=D, y=G, mode='lines', name='Gear', hoverinfo='skip'), row=2, col=2)
        fig.add_trace(go.Scattergl(x=[D[0]], y=[G[0]], mode='markers', name='•', hoverinfo='skip'), row=2, col=2)

    fig.add_trace(go.Indicator(mode="gauge+number", value=float(S[0]), gauge={'axis': {'range': [0, spd_max]}}, title={'text': "Speed"}), row=3, col=2)

    # Frames (only tiny updates; use arrays to avoid Pandas overhead)
    frames = []
    for i in range(n):
        j0 = i - trail_len if i - trail_len > 0 else 0
        frames.append(go.Frame(
            name=str(i),
            data=[
                go.Scattergl(x=[X[i]], y=[Y[i]]),                    # car
                go.Scattergl(x=X[j0:i+1], y=Y[j0:i+1]),              # trail
                go.Scattergl(x=[D[i]], y=[S[i]]),                    # speed cursor
                go.Scattergl(x=[D[i]], y=[T[i]]) if T is not None else go.Scattergl(),
                go.Scattergl(x=[D[i]], y=[G[i]]) if G is not None else go.Scattergl(),
                go.Indicator(value=float(S[i]))                      # gauge
            ]
        ))
    fig.frames = frames

    frame_ms = int(1000 / max(1, fps))
    fig.update_layout(
        height=800, showlegend=False, title="Live Lap Animation (fast)",
        uirevision=True,  # keep view stable on reruns
        updatemenus=[{
            "type":"buttons","x":0.02,"y":1.12,"xanchor":"left",
            "buttons":[
                {"label":"▶ Play","method":"animate",
                 "args":[None,{"fromcurrent":True,"mode":"immediate","frame":{"duration":frame_ms,"redraw":False}}]},
                {"label":"⏸ Pause","method":"animate",
                 "args":[[None],{"mode":"immediate","frame":{"duration":0,"redraw":False}}]}
            ]}],
        sliders=[{"y":-0.05,"active":0,"steps":[{"args":[[str(k)],{"mode":"immediate","frame":{"duration":0,"redraw":False}}],"label":str(k),"method":"animate"} for k in range(n)]}]
    )
    fig.update_xaxes(title_text="Distance (m)", row=1, col=2)
    fig.update_yaxes(title_text="Speed (km/h)", row=1, col=2)
    fig.update_xaxes(title_text="Distance (m)", row=2, col=2)
    fig.update_yaxes(title_text="Throttle / Gear", row=2, col=2)
    return fig


def render_live_frame(anim, i: int, trail_len: int = 50, speed_max: float | None = None) -> go.Figure:
    X = anim["X"].to_numpy()
    Y = anim["Y"].to_numpy()
    D = anim["Distance"].to_numpy()
    S = anim["Speed"].to_numpy()
    T = anim["Throttle"].to_numpy() if "Throttle" in anim else None
    G = anim["nGear"].to_numpy() if "nGear" in anim else None

    j0 = max(0, i - trail_len)
    spd_max = (speed_max if speed_max is not None else float(np.nanmax(S) * 1.05))

    fig = make_subplots(
        rows=3, cols=2, column_widths=[0.55, 0.45],
        specs=[[{"type":"xy"},{"type":"xy"}],[None,{"type":"xy"}],[None,{"type":"domain"}]],
        vertical_spacing=0.08
    )

    # Track (static line) + trail + car dot
    fig.add_trace(go.Scattergl(x=X, y=Y, mode="lines", line=dict(width=1), hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scattergl(x=X[j0:i+1], y=Y[j0:i+1], mode="lines", hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scattergl(x=[X[i]], y=[Y[i]], mode="markers", marker=dict(size=10), hoverinfo="skip"), row=1, col=1)
    fig.update_yaxes(scaleanchor="x", scaleratio=1, row=1, col=1)

    # Right: static lines + cursors
    fig.add_trace(go.Scattergl(x=D, y=S, mode="lines", hoverinfo="skip", name="Speed"), row=1, col=2)
    fig.add_trace(go.Scattergl(x=[D[i]], y=[S[i]], mode="markers", hoverinfo="skip"), row=1, col=2)

    if T is not None:
        fig.add_trace(go.Scattergl(x=D, y=T, mode="lines", hoverinfo="skip", name="Throttle"), row=2, col=2)
        fig.add_trace(go.Scattergl(x=[D[i]], y=[T[i]], mode="markers", hoverinfo="skip"), row=2, col=2)

    if G is not None:
        fig.add_trace(go.Scattergl(x=D, y=G, mode="lines", hoverinfo="skip", name="Gear"), row=2, col=2)
        fig.add_trace(go.Scattergl(x=[D[i]], y=[G[i]], mode="markers", hoverinfo="skip"), row=2, col=2)

    # Gauge
    fig.add_trace(go.Indicator(mode="gauge+number",
                               value=float(S[i]),
                               gauge={"axis": {"range": [0, spd_max]}},
                               title={"text": "Speed"}),
                  row=3, col=2)

    fig.update_layout(height=800, showlegend=False, margin=dict(t=60, r=20, l=20, b=10),
                      title=f"Live Lap — frame {i+1}/{len(anim)}")
    fig.update_xaxes(title_text="Distance (m)", row=1, col=2)
    fig.update_yaxes(title_text="Speed (km/h)", row=1, col=2)
    fig.update_xaxes(title_text="Distance (m)", row=2, col=2)
    fig.update_yaxes(title_text="Throttle / Gear", row=2, col=2)
    return fig
