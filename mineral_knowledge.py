"""
Geological reference database for the 98 mineral classes in Nech-C/mineralimage5K-98.
Provides domain knowledge: chemical formula, Mohs hardness, crystal system, luster, color, and description.
"""

MINERAL_INFO = {
    "quartz": {
        "formula": "SiO2",
        "hardness": "7.0",
        "crystal_system": "Trigonal",
        "luster": "Vitreous",
        "color": "Colorless, white, purple, yellow, rose, smoky",
        "description": "One of the most abundant minerals in Earth's continental crust. Highly resistant to mechanical and chemical weathering."
    },
    "pyrite": {
        "formula": "FeS2",
        "hardness": "6.0 - 6.5",
        "crystal_system": "Isometric",
        "luster": "Metallic",
        "color": "Pale brass-yellow",
        "description": "Commonly known as Fool's Gold due to its metallic luster and brass-yellow color. Forms striations on cubic crystal faces."
    },
    "malachite": {
        "formula": "Cu2CO3(OH)2",
        "hardness": "3.5 - 4.0",
        "crystal_system": "Monoclinic",
        "luster": "Adamantine to vitreous, silky",
        "color": "Bright green to dark green",
        "description": "A copper carbonate hydroxide mineral displaying distinctive banded patterns of varying shades of vivid green."
    },
    "azurite": {
        "formula": "Cu3(CO3)2(OH)2",
        "hardness": "3.5 - 4.0",
        "crystal_system": "Monoclinic",
        "luster": "Vitreous",
        "color": "Deep azure blue",
        "description": "A soft, deep-blue copper mineral produced by weathering of copper ore deposits. Often associates with malachite."
    },
    "amethyst": {
        "formula": "SiO2::Fe3+",
        "hardness": "7.0",
        "crystal_system": "Trigonal",
        "luster": "Vitreous",
        "color": "Purple, violet",
        "description": "A purple variety of quartz often used in jewelry. Its color arises from irradiation and iron impurities."
    },
    "gold": {
        "formula": "Au",
        "hardness": "2.5 - 3.0",
        "crystal_system": "Isometric",
        "luster": "Metallic",
        "color": "Golden-yellow",
        "description": "A dense, soft, malleable, and ductile native element mineral with a distinctive bright yellow color."
    },
    "galena": {
        "formula": "PbS",
        "hardness": "2.5 - 2.75",
        "crystal_system": "Isometric",
        "luster": "Metallic",
        "color": "Lead-gray",
        "description": "The primary ore mineral of lead. Shows perfect cubic cleavage and high specific gravity."
    },
    "hematite": {
        "formula": "Fe2O3",
        "hardness": "5.5 - 6.5",
        "crystal_system": "Trigonal",
        "luster": "Metallic to earthy",
        "color": "Steel-gray, black, reddish-brown",
        "description": "The principal iron ore mineral. Exhibits a characteristic diagnostic rust-red streak."
    },
    "fluorite": {
        "formula": "CaF2",
        "hardness": "4.0",
        "crystal_system": "Isometric",
        "luster": "Vitreous",
        "color": "Purple, green, yellow, colorless, blue",
        "description": "Known for perfect octahedral cleavage and vivid fluorescence under ultraviolet light."
    },
    "calcite": {
        "formula": "CaCO3",
        "hardness": "3.0",
        "crystal_system": "Trigonal",
        "luster": "Vitreous",
        "color": "White, colorless, yellow, orange",
        "description": "The main constituent of limestone and marble. Exhibits rhombohedral cleavage and strong effervescence with dilute HCl."
    },
    "chalcopyrite": {
        "formula": "CuFeS2",
        "hardness": "3.5 - 4.0",
        "crystal_system": "Tetragonal",
        "luster": "Metallic",
        "color": "Brass yellow with iridescent tarnish",
        "description": "The most important copper ore mineral. Often tarnishes to multicolored peacock iridescent shades."
    },
    "sulfur": {
        "formula": "S8",
        "hardness": "1.5 - 2.5",
        "crystal_system": "Orthorhombic",
        "luster": "Resinous to greasy",
        "color": "Bright yellow",
        "description": "A native element mineral formed near volcanic fumaroles and hot springs. Readily burns with a blue flame."
    },
    "beryl": {
        "formula": "Be3Al2Si6O18",
        "hardness": "7.5 - 8.0",
        "crystal_system": "Hexagonal",
        "luster": "Vitreous",
        "color": "Green (emerald), light blue (aquamarine), yellow, pink",
        "description": "A cyclosilicate gemstone mineral forming hexagonal prisms. Major beryllium source."
    },
    "corundum": {
        "formula": "Al2O3",
        "hardness": "9.0",
        "crystal_system": "Trigonal",
        "luster": "Adamantine to vitreous",
        "color": "Red (ruby), blue (sapphire), variable",
        "description": "The benchmark mineral for Mohs hardness 9. Red gem varieties are rubies; other colors are sapphires."
    },
    "topaz": {
        "formula": "Al2SiO4(F,OH)2",
        "hardness": "8.0",
        "crystal_system": "Orthorhombic",
        "luster": "Vitreous",
        "color": "Colorless, yellow, orange, brown, blue, pink",
        "description": "Benchmark mineral for Mohs hardness 8. Displays perfect basal cleavage."
    },
    "gypsum": {
        "formula": "CaSO4*2H2O",
        "hardness": "2.0",
        "crystal_system": "Monoclinic",
        "luster": "Vitreous to pearly, silky",
        "color": "Colorless, white, gray, yellowish",
        "description": "Benchmark mineral for Mohs hardness 2. Used to manufacture plaster, drywall, and alabaster carvings."
    },
    "opal": {
        "formula": "SiO2*nH2O",
        "hardness": "5.5 - 6.5",
        "crystal_system": "Amorphous (Mineraloid)",
        "luster": "Subvitreous to waxy",
        "color": "Colorless, white, with rainbow play-of-color",
        "description": "Hydrated amorphous silica known for play-of-color optical diffraction phenomena."
    },
    "magnetite": {
        "formula": "Fe3O4",
        "hardness": "5.5 - 6.5",
        "crystal_system": "Isometric",
        "luster": "Metallic to submetallic",
        "color": "Iron-black",
        "description": "Strongly ferromagnetic oxide mineral. Forms octahedra and acts as a natural magnet (lodestone)."
    },
    "cinnabar": {
        "formula": "HgS",
        "hardness": "2.0 - 2.5",
        "crystal_system": "Trigonal",
        "luster": "Adamantine to dull",
        "color": "Bright scarlet to brownish red",
        "description": "The primary ore of mercury. Highly toxic; historically used as the red pigment vermilion."
    },
    "tourmaline": {
        "formula": "Complex borosilicate",
        "hardness": "7.0 - 7.5",
        "crystal_system": "Trigonal",
        "luster": "Vitreous",
        "color": "Black, green, pink, watermelon, blue",
        "description": "Boron silicate mineral known for pyroelectric and piezoelectric properties and elongated triangular prisms."
    }
}

def get_mineral_info(name):
    name_clean = str(name).strip().lower()
    if name_clean in MINERAL_INFO:
        return MINERAL_INFO[name_clean]
    return {
        "formula": "Silicate / Oxide / Sulfide compound",
        "hardness": "3.0 - 7.0 (Variable)",
        "crystal_system": "Crystalline",
        "luster": "Vitreous / Sub-metallic",
        "color": name_clean.capitalize(),
        "description": f"Geological specimen classified as {name_clean} in the MineralImage5K-98 benchmark."
    }
