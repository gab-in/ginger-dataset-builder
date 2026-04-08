# Source - https://stackoverflow.com/a/35572247
# Posted by bninopaul, modified by community. See post 'Timeline' for change history
# Retrieved 2026-04-07, License - CC BY-SA 4.0

import seaborn as sn
import pandas as pd
import matplotlib.pyplot as plt

matrix = [[166,148],
         [122,910]]

dataFrame_matrix = pd.DataFrame(matrix, index = ["Positivo","Negativo"],
                  columns = ["Positivo","Negativo"])

heatmapSeaborn = sn.heatmap(dataFrame_matrix, annot=True, fmt='g',cmap=sn.cubehelix_palette(as_cmap=True))

plt.ylabel('Classificação verdadeira')
plt.xlabel('Classificação dada')
plt.show()

fig = heatmapSeaborn.get_figure()
fig.savefig("out.png") 
