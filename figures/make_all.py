"""Redraw every figure of the paper from the stored results into figures/out/ and print the tables."""
import fig2
import fig3
import fig4
import fig5
import fig6
import fig7
import tables

if __name__ == "__main__":
    for module in (fig2, fig3, fig4, fig5, fig6, fig7, tables):
        module.main()
