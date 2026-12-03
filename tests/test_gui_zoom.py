"""Zooming on a figure page: the wheel about the cursor, and a panel opened
in a window of its own."""
import numpy as np
import pytest

pytest.importorskip('PySide6')


def test_wheel_zoom_and_panel_window():
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.backend_bases import MouseEvent
    from matplotlib.figure import Figure
    import cva_gui as G
    app = G.QApplication.instance() or G.QApplication([])
    fig = Figure(figsize=(10, 6))
    a, b = fig.subplots(2, 1, sharex=True)
    a.plot(np.arange(100.0), np.arange(100.0) ** 2)
    b.semilogy(np.arange(1, 101.0), np.arange(1, 101.0))
    b.set_xlabel('time, s')
    im_ax = fig.add_axes([0.8, 0.6, 0.1, 0.2])
    fig.colorbar(im_ax.imshow(np.eye(3)), ax=im_ax)
    tab = G.FigureTab(fig)
    tab.resize(900, 600)
    tab.show()
    app.processEvents()

    def wheel(ax, x, y, step, key=None):
        px = ax.transData.transform((x, y))
        tab.canvas.callbacks.process('scroll_event', MouseEvent(
            'scroll_event', tab.canvas, px[0], px[1], step=step, key=key))

    x0, y0 = a.get_xlim(), a.get_ylim()
    wheel(a, 50.0, 2500.0, 1)                    # in, both directions
    assert np.diff(a.get_xlim()) < np.diff(x0)
    assert np.diff(a.get_ylim()) < np.diff(y0)
    x1, y1 = a.get_xlim(), a.get_ylim()
    wheel(a, 50.0, 2500.0, 1, key='x')           # x alone
    assert np.diff(a.get_xlim()) < np.diff(x1) and a.get_ylim() == y1
    lo, hi = b.get_ylim()
    wheel(b, 50.0, 10.0, 1, key='y')             # a log axis stays valid
    assert lo < b.get_ylim()[0] < 10.0 < b.get_ylim()[1] < hi
    tab.toolbar.home()
    assert np.allclose(a.get_xlim(), x0) and np.allclose(a.get_ylim(), y0)

    win = tab.pop_out(a)                         # a panel alone
    alone = win.findChild(G.FigureTab).fig
    assert len(alone.axes) == 1
    assert alone.axes[0].get_xlabel() == 'time, s'   # from the panel below
    assert len(alone.axes[0].lines) == 1 and len(fig.axes) == 4
    win.close()
    win = tab.pop_out(im_ax)                     # a picture keeps its bar
    assert len(win.findChild(G.FigureTab).fig.axes) == 2
    win.close()
    tab.close()


def test_every_plain_panel_gets_gridlines():
    import numpy as np
    from matplotlib.figure import Figure
    from cva_gui import add_grids
    fig = Figure()
    a, b = fig.subplots(1, 2)
    a.plot([0, 1], [0, 1])
    im = b.imshow(np.zeros((3, 3)))
    fig.colorbar(im, ax=b)
    add_grids(fig)
    assert all(g.get_visible() for g in a.get_xgridlines() + a.get_ygridlines())
    assert not any(g.get_visible() for g in b.get_xgridlines())


def test_wide_titles_are_wrapped_and_clear_the_page_title():
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from cva_gui import fit_titles
    fig = Figure(figsize=(10, 6))
    FigureCanvasAgg(fig)
    a, b = fig.subplots(1, 2)
    a.set_title('a description of this panel that is far too long to fit '
                'above it and would run across the panel beside it')
    b.set_title('short')
    fig.suptitle('the page title\nwith a second line')
    fig.subplots_adjust(top=0.97)
    fit_titles(fig)
    r = fig.canvas.get_renderer()
    box = a.title.get_window_extent(r)
    assert box.width <= 1.1 * a.get_window_extent(r).width
    assert box.y1 < fig._suptitle.get_window_extent(r).y0
