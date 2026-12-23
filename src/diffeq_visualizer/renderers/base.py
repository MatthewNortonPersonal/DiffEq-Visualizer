"""
Renderer interface that every backend (matplotlib, pygame, ...) implements,
so app.py can drive any of them identically.

Will define an ABC with roughly:
    setup(bounds) -> None          # prepare the drawing surface/window
    draw(positions) -> None        # render one frame given current dot positions
    run(update_fn) -> None         # own the animation/event loop, calling
                                    # update_fn() once per frame to advance
                                    # the simulation before drawing
"""
