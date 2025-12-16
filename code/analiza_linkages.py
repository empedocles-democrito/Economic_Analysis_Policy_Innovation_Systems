import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px

# 1. Leer Excel (detecta delimitador automáticamente)
ruta = '/Users/rgarrido/Documents/Investigacion/Value of Logistics/Coeficientes_Ghosh/Linkages_Forward_Backward/Linkages_y_GDP_2022_reformateado.xlsx'
df = pd.read_excel(ruta)

# 2. Sectors de interés
sectores_clave = ['D86T88', 'D36T39', 'D41T43', 'D85', 'D50', 'D68', 'D35', 'D29', 'D52', 'D25']

# 3. Subset con los sectores de interés
df_sectores = df[['Pais'] + sectores_clave].copy()

# 4. Resumen estadístico
resumen = df_sectores.describe().T[['mean', 'std', 'min', 'max']]
resumen['sector'] = resumen.index

# 5. Top 5 y Bottom 5 por sector
extremos = {}
for sector in sectores_clave:
    top5 = df_sectores[['Pais', sector]].sort_values(by=sector, ascending=False).head(5)
    bottom5 = df_sectores[['Pais', sector]].sort_values(by=sector, ascending=True).head(5)
    extremos[sector] = {'top5': top5, 'bottom5': bottom5}

# 6. Boxplot para visualización general
plt.figure(figsize=(14, 6))
df_melt = df_sectores.melt(id_vars='Pais', var_name='Sector', value_name='Forward_Linkage')
sns.boxplot(data=df_melt, x='Sector', y='Forward_Linkage')
plt.xticks(rotation=45)
plt.title('Distribución de Forward Linkages por Sector (81 economías)')
plt.tight_layout()
plt.show()

# 7. Heatmap con valores estandarizados (Z-score)
from scipy.stats import zscore
df_heatmap = df_sectores.set_index('Pais')
df_z = df_heatmap.apply(zscore)
plt.figure(figsize=(16, 10))
sns.heatmap(df_z, cmap='coolwarm', center=0, cbar_kws={'label': 'Z-score'}, yticklabels=False)
plt.title('Heatmap Estandarizado de Forward Linkages')
plt.xlabel('Sector')
plt.tight_layout()
plt.show()

# 8. Gráfico interactivo con Plotly
fig = px.parallel_coordinates(
    df_sectores, color='D68',  # Color por real estate como ejemplo
    dimensions=sectores_clave,
    labels={col: col for col in sectores_clave},
    title="Forward Linkages por Sector - Comparación Interactiva"
)
fig.show()
