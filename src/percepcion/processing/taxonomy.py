"""Taxonomía de negocio para etiquetar temas.

Se definió a partir de lo que pregunta Mercadeo (productos, promociones, quejas)
y del portafolio de un retail de tecnología y electrodomésticos. Las palabras
están sin tildes y en minúscula porque el texto se normaliza igual.
"""

CATEGORIES: dict[str, list[str]] = {
    "Celulares": ["celular", "smartphone", "iphone", "galaxy", "telefono", "redmi", "motorola"],
    "Televisores": ["televisor", "tv", "smart tv", "pantalla", "oled", "qled"],
    "Computadores y tablets": ["portatil", "laptop", "computador", "pc", "tablet", "ipad", "macbook"],
    "Electrodomésticos": ["nevera", "lavadora", "secadora", "estufa", "horno", "microondas", "aire acondicionado",
                           "nevecon", "licuadora", "freidora", "aspiradora", "electrodomestico"],
    "Audio": ["audifonos", "parlante", "barra de sonido", "airpods", "sonido"],
    "Videojuegos": ["consola", "playstation", "ps5", "xbox", "nintendo", "videojuego"],
    "Hogar y muebles": ["colchon", "mueble", "sofa", "comedor", "cama"],
    "Motos y movilidad": ["moto", "bicicleta", "patineta", "scooter"],
}

PROMOTIONS: dict[str, list[str]] = {
    "Black Friday / Black Days": ["black friday", "blackfriday", "black days"],
    "Campaña Mundial / Richard Ríos": ["richard rios", "richard", "mundial", "seleccion colombia", "la sele",
                                       "futbol", "partido"],
    "Aniversario Alkomprar": ["aniversario"],
    "Gangas / Mega Tecno": ["ganga", "mega tecno"],
    "Cyber Monday / Cyber días": ["cyber", "ciber"],
    "Día sin IVA": ["sin iva", "dia sin iva"],
    "Hot Sale": ["hot sale"],
    "Temporada de prima": ["prima"],
    "Navidad / fin de año": ["navidad", "navideno", "fin de ano", "diciembre"],
    "Amor y amistad": ["amor y amistad"],
    "Descuentos y ofertas": ["descuento", "oferta", "promocion", "rebaja", "% off", "precio especial", "liquidacion"],
    "Crédito y cuotas": ["cuotas", "credito", "sin intereses", "financiacion", "addi", "sistecredito"],
    "Cupones y bonos": ["cupon", "bono", "codigo de descuento", "cashback"],
}

COMPLAINTS: dict[str, list[str]] = {
    "Entregas y envíos": ["entrega", "envio", "domicilio", "transportadora", "no ha llegado", "no llego",
                          "retraso", "demora", "guia"],
    "Servicio al cliente": ["servicio al cliente", "atencion", "asesor", "chat", "linea", "no responden",
                            "pesimo servicio", "mal servicio", "call center"],
    "Garantías y devoluciones": ["garantia", "devolucion", "reembolso", "cambio", "devolver", "defectuoso",
                                 "danado", "servicio tecnico"],
    "Pagos y cobros": ["pago", "cobro", "tarjeta", "pse", "rechazad", "doble cobro", "factura"],
    "App y página web": ["app", "aplicacion", "pagina", "web", "se cierra", "error", "no carga", "actualizacion",
                         "login", "contrasena"],
    "Precios y publicidad engañosa": ["publicidad enganosa", "engano", "precio falso", "subieron el precio",
                                      "inflan", "no respetan el precio"],
    "Stock y disponibilidad": ["agotado", "sin stock", "no hay disponibilidad", "cancelaron mi pedido",
                               "cancelaron el pedido"],
}

BRANDS = ["samsung", "apple", "iphone", "xiaomi", "motorola", "lg", "sony", "lenovo", "hp", "asus", "acer",
          "huawei", "honor", "oppo", "whirlpool", "mabe", "haceb", "challenger", "kalley", "electrolux", "jbl",
          "nintendo", "playstation", "xbox", "tcl", "hisense", "dell"]
