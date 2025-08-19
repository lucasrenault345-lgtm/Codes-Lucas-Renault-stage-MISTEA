import numpy as np
import matplotlib
matplotlib.use("TkAgg")  # backend non interactif (pas de fenêtre GUI)
import matplotlib.pyplot as plt

from ModuleEstimationBLW2 import LW_model, dLW_dB, dLW_dLW2, Moindre_carre_non_lineaire_gradient_LW, LW_data, Age, safedvd, safelog, safeexp

Age1 = 40
Age2 = 76

# INPUTS

Annee = 2022                     # Choisir entre 2022 et 2023
Lot = 'Parcours'                       # Choisir entre Parcours et Claustration, attention à bien laisser les apostrophes.
Sexe = 1                      # Choisir entre 1 (Mâle) et 2 (Femelle)


moyennes_LW = LW_data(Annee,Lot,Sexe)[0]         # On définit l'array qui contient les moyennes des poids en selectionnant le groupe de poulet selon l'année (2022/2023),
                                                        # le sexe (Mâle/Femelle) et le Lot (Parcours/Claustraion), on a alors 8 groupes différents.
sigmas = LW_data(Annee,Lot,Sexe)[1]


plt.xlabel("Temps(jours)")
plt.ylabel("Poids Vif moyen (Kg)")  
plt.xlim(38,78)                       # On définit l'intervalle des abscisses qui apparaîtront sur le graphe.
plt.plot(np.arange(Age1, Age2 + 1),moyennes_LW, 'o-', label="Moyennes du poids vif")       # On trace les moyennes.
plt.errorbar(np.arange(Age1, Age2 + 1),moyennes_LW, yerr=sigmas, ecolor='red', elinewidth=1, fmt='none', label="Écart-type")     # On trace le écarts-types pour le moyennes correspondantes.
plt.legend(loc='lower left')
plt.show()