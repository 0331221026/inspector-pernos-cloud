import os
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy import ndimage
from supabase import create_client, Client

# --- CONFIGURACIÓN DE PÁGINA ---
st.set_page_config(
    page_title="Inspector & Dashboard de Pernos",
    page_icon="🔩",
    layout="wide"
)

# --- CONEXIÓN A SUPABASE ---
@st.cache_resource
def init_supabase() -> Client | None:
    try:
        url = st.secrets["SUPABASE_URL"].strip().replace(" ", "")
        key = st.secrets["SUPABASE_KEY"].strip().replace(" ", "")
        return create_client(url, key)
    except Exception:
        return None

supabase = init_supabase()

# --- UTILIDADES DE VISIÓN POR COMPUTADOR ---
def obtener_fuente(tamano: int):
    rutas_fuente = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ]
    for ruta in rutas_fuente:
        if os.path.exists(ruta):
            try:
                return ImageFont.truetype(ruta, tamano)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=tamano)
    except TypeError:
        return ImageFont.load_default()


def binarizar_imagen(img_rgb: Image.Image, modo: str, umbral: int) -> Image.Image:
    if modo == "Canal R (Rojo)":
        base, _, _ = img_rgb.split()
    elif modo == "Canal G (Verde)":
        _, base, _ = img_rgb.split()
    elif modo == "Canal B (Azul)":
        _, _, b = img_rgb.split()
        base = b
    else:
        base = img_rgb.convert("L")
    return base.point(lambda p: 255 if p >= umbral else 0)


def detectar_y_clasificar_pernos(
    img_rgb: Image.Image,
    modo: str,
    umbral: int,
    min_px: int,
    polaridad: str,
    criterio: str,
    lim_peq: int,
    lim_med: int
) -> list[dict]:
    binaria = binarizar_imagen(img_rgb, modo, umbral)
    arr = np.array(binaria)
    mascara = (arr == 0) if polaridad.startswith("Oscuros") else (arr == 255)

    etiquetas, num_features = ndimage.label(mascara)
    if num_features == 0:
        return []

    objetos = ndimage.find_objects(etiquetas)
    areas = ndimage.sum(mascara, etiquetas, range(1, num_features + 1))

    bloques = []
    for slc, area_val in zip(objetos, areas):
        area = int(area_val)
        if slc is None or area < min_px:
            continue

        y1, y2 = slc[0].start, slc[0].stop - 1
        x1, x2 = slc[1].start, slc[1].stop - 1
        ancho = x2 - x1 + 1
        alto = y2 - y1 + 1
        largo = max(ancho, alto)
        grosor = min(ancho, alto)
        orientacion = "Horizontal" if ancho >= alto else "Vertical"

        valor_comp = area if criterio == "Área (px)" else largo
        if valor_comp < lim_peq:
            clase = "Pequeño"
        elif valor_comp <= lim_med:
            clase = "Mediano"
        else:
            clase = "Grande"

        bloques.append({
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "ancho": ancho, "alto": alto,
            "largo": largo, "grosor": grosor,
            "area": area, "orientacion": orientacion,
            "clase": clase
        })

    bloques.sort(key=lambda b: (b["y1"] // 80, b["x1"]))
    for i, b in enumerate(bloques, start=1):
        b["id"] = i
    return bloques


def renderizar_imagen_analizada(
    img_rgb: Image.Image,
    bloques: list[dict],
    modo: str,
    umbral: int,
    tamano_letra: int,
    estilo_etiqueta: str
) -> Image.Image:
    if modo == "Canal R (Rojo)":
        r, _, _ = img_rgb.split()
        cero = Image.new("L", img_rgb.size, 0)
        base = Image.merge("RGB", (r, cero, cero))
    elif modo == "Canal G (Verde)":
        _, g, _ = img_rgb.split()
        cero = Image.new("L", img_rgb.size, 0)
        base = Image.merge("RGB", (cero, g, cero))
    elif modo == "Canal B (Azul)":
        _, _, b = img_rgb.split()
        cero = Image.new("L", img_rgb.size, 0)
        base = Image.merge("RGB", (cero, cero, b))
    elif modo == "Escala de grises":
        base = img_rgb.convert("L").convert("RGB")
    elif modo == "Binarización":
        base = binarizar_imagen(img_rgb, modo, umbral).convert("RGB")
    elif modo == "Resaltado de Pernos":
        oscurecida = img_rgb.point(lambda p: int(p * 0.35))
        mascara_obj = binarizar_imagen(img_rgb, modo, umbral).point(lambda p: 255 if p == 0 else 0)
        base = Image.composite(img_rgb, oscurecida, mascara_obj)
    else:
        base = img_rgb.copy()

    if not bloques:
        return base

    draw = ImageDraw.Draw(base)
    fuente = obtener_fuente(tamano_letra)
    paleta = {
        "Pequeño": ("#00b4ff", "#06263d", "#8ce0ff"),
        "Mediano": ("#ff9900", "#3d2200", "#ffd280"),
        "Grande":  ("#00e640", "#083314", "#8cffab"),
    }

    for b in bloques:
        clase = b["clase"]
        if modo in ("Clasificación por Tamaño", "Resaltado de Pernos"):
            borde, fondo_txt, color_txt = paleta[clase]
        else:
            borde, fondo_txt, color_txt = ("#00e640", "#083314", "#8cffab")

        draw.rectangle([b["x1"], b["y1"], b["x2"], b["y2"]], outline=borde, width=4)

        if modo == "Cotas Técnicas (Largo × Grosor)":
            cx = (b["x1"] + b["x2"]) // 2
            cy = (b["y1"] + b["y2"]) // 2
            draw.line([(b["x1"], cy), (b["x2"], cy)], fill="#ffde00", width=3)
            draw.line([(cx, b["y1"]), (cx, b["y2"])], fill="#00e5ff", width=3)

        if estilo_etiqueta == "Solo Largo × Grosor":
            etq = f'#{b["id"]} {b["largo"]}×{b["grosor"]}px'
        elif estilo_etiqueta == "Solo Clase":
            etq = f'#{b["id"]} {b["clase"].upper()}'
        elif estilo_etiqueta == "Área (px) + Clase":
            etq = f'#{b["id"]} {b["area"]:,}px [{b["clase"][0]}]'
        else:
            etq = f'#{b["id"]} {b["largo"]}×{b["grosor"]}px ({b["clase"]})'

        bbox_txt = draw.textbbox((0, 0), etq, font=fuente)
        tw = bbox_txt[2] - bbox_txt[0]
        th = bbox_txt[3] - bbox_txt[1]
        tx = max(2, min(base.width - tw - 8, b["x1"]))
        ty = b["y1"] - th - 10
        if ty < 2:
            ty = min(base.height - th - 6, b["y2"] + 4)

        draw.rectangle([tx - 4, ty - 2, tx + tw + 6, ty + th + 4], fill=fondo_txt, outline=borde, width=2)
        draw.text((tx + 1, ty), etq, fill=color_txt, font=fuente)

    return base


def guardar_lote_en_supabase(resultados: list[dict], lote_nombre: str, params: dict) -> bool:
    if supabase is None:
        st.error("No hay conexión con Supabase. Revisa tus Secrets en Streamlit Cloud.")
        return False

    try:
        for item in resultados:
            registro_img = {
                "lote_nombre": lote_nombre,
                "imagen_nombre": item["archivo"],
                "umbral": params["umbral"],
                "min_pixeles": params["min_px"],
                "criterio": params["criterio"],
                "total_pernos": item["total"],
                "pequenos": item["peq"],
                "medianos": item["med"],
                "grandes": item["gra"],
            }
            resp = supabase.table("inspecciones_lote").insert(registro_img).execute()
            inspeccion_id = resp.data[0]["id"]

            if item["bloques"]:
                filas_pernos = [
                    {
                        "inspeccion_id": inspeccion_id,
                        "perno_num": b["id"],
                        "clase": b["clase"],
                        "largo_px": b["largo"],
                        "grosor_px": b["grosor"],
                        "area_px": b["area"],
                        "orientacion": b["orientacion"],
                    }
                    for b in item["bloques"]
                ]
                supabase.table("detalle_pernos").insert(filas_pernos).execute()
        return True
    except Exception as exc:
        st.error(f"Error al guardar en Supabase: {exc}")
        return False


# --- BARRA LATERAL DE PARÁMETROS ---
with st.sidebar:
    st.header("⚙️ Parámetros de Visión")
    modo_vista = st.selectbox(
        "Modo de visualización",
        [
            "Clasificación por Tamaño",
            "Cotas Técnicas (Largo × Grosor)",
            "Resaltado de Pernos",
            "Original RGB",
            "Binarización",
            "Canal R (Rojo)",
            "Canal G (Verde)",
            "Canal B (Azul)",
            "Escala de grises",
        ]
    )
    umbral = st.slider("Umbral de binarización (T)", 0, 255, 235)
    min_px = st.number_input("Área mínima de bloque (px)", min_value=50, max_value=500000, value=1500, step=250)
    polaridad = st.radio("Objetos a detectar", ["Oscuros (0)", "Claros (255)"], horizontal=True)

    st.divider()
    st.subheader("📏 Reglas de Clasificación")
    criterio = st.selectbox("Clasificar según", ["Largo (px)", "Área (px)"])
    if criterio == "Largo (px)":
        lim_peq = st.number_input("Pequeño si Largo < (px)", min_value=1, value=260, step=10)
        lim_med = st.number_input("Mediano hasta Largo ≤ (px)", min_value=1, value=350, step=10)
    else:
        lim_peq = st.number_input("Pequeño si Área < (px)", min_value=100, value=16000, step=500)
        lim_med = st.number_input("Mediano hasta Área ≤ (px)", min_value=100, value=30000, step=500)

    st.divider()
    st.subheader("🔠 Etiquetas en Imagen")
    tamano_letra = st.slider("Tamaño de letra (px)", 12, 60, 24, step=2)
    estilo_etiqueta = st.selectbox(
        "Texto del recuadro",
        ["ID + Largo×Grosor + Clase", "Solo Largo × Grosor", "Solo Clase", "Área (px) + Clase"]
    )

# --- INTERFAZ PRINCIPAL CON PESTAÑAS ---
st.title("🔩 Sistema Cloud de Inspección y Clasificación de Pernos")

tab_inspeccion, tab_dashboard = st.tabs(["📸 1. Inspección de Lote y Envío", "📊 2. Dashboard en la Nube (Supabase)"])

# ==============================================================================
# PESTAÑA 1: CARGA, ANÁLISIS Y ENVÍO A SUPABASE
# ==============================================================================
with tab_inspeccion:
    col_lote, col_upload = st.columns([1, 2])
    with col_lote:
        nombre_lote = st.text_input("Nombre o código del lote", value="Lote_01")
    with col_upload:
        archivos = st.file_uploader(
            "Sube una o varias imágenes de pernos (JPG / PNG)",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True
        )

    if archivos:
        resultados_batch = []
        imagenes_procesadas = {}

        for archivo in archivos:
            img_orig = ImageOps.exif_transpose(Image.open(archivo)).convert("RGB")
            bloques = detectar_y_clasificar_pernos(
                img_orig, modo_vista, umbral, min_px, polaridad, criterio, lim_peq, lim_med
            )
            img_render = renderizar_imagen_analizada(
                img_orig, bloques, modo_vista, umbral, tamano_letra, estilo_etiqueta
            )
            peq = sum(1 for b in bloques if b["clase"] == "Pequeño")
            med = sum(1 for b in bloques if b["clase"] == "Mediano")
            gra = sum(1 for b in bloques if b["clase"] == "Grande")

            resultados_batch.append({
                "archivo": archivo.name,
                "total": len(bloques),
                "peq": peq,
                "med": med,
                "gra": gra,
                "bloques": bloques
            })
            imagenes_procesadas[archivo.name] = img_render

        tot_pernos = sum(r["total"] for r in resultados_batch)
        tot_peq = sum(r["peq"] for r in resultados_batch)
        tot_med = sum(r["med"] for r in resultados_batch)
        tot_gra = sum(r["gra"] for r in resultados_batch)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Imágenes en lote", len(archivos))
        m2.metric("Total Pernos", tot_pernos)
        m3.metric("🔵 Pequeños", tot_peq)
        m4.metric("🟠 Medianos", tot_med)
        m5.metric("🟢 Grandes", tot_gra)

        if st.button("☁️ Guardar todo este lote en Supabase", type="primary", use_container_width=True):
            with st.spinner("Enviando datos e inventario de pernos a Supabase..."):
                ok = guardar_lote_en_supabase(
                    resultados_batch,
                    nombre_lote.strip() or "Sin_Lote",
                    {"umbral": umbral, "min_px": min_px, "criterio": criterio}
                )
            if ok:
                st.success(f"¡Listo! Se guardaron {len(archivos)} imágenes y {tot_pernos} pernos en Supabase.")

        st.divider()

        nombres_imgs = [r["archivo"] for r in resultados_batch]
        img_elegida = st.select_slider("Explorar imagen del lote:", options=nombres_imgs)
        res_actual = next(r for r in resultados_batch if r["archivo"] == img_elegida)

        col_img, col_tabla = st.columns([3, 2])
        with col_img:
            st.image(imagenes_procesadas[img_elegida], caption=f"Vista analizada: {img_elegida}", use_container_width=True)
        with col_tabla:
            st.subheader(f"Detalle: {img_elegida}")
            if res_actual["bloques"]:
                df_det = pd.DataFrame(res_actual["bloques"])[
                    ["id", "clase", "largo", "grosor", "area", "orientacion"]
                ]
                df_det.columns = ["#", "Clase", "Largo (px)", "Grosor (px)", "Área (px)", "Posición"]
                st.dataframe(df_det, use_container_width=True, hide_index=True)
            else:
                st.warning("No se detectaron pernos con el umbral actual.")

        st.subheader("Resumen por imagen del lote actual")
        df_lote = pd.DataFrame(resultados_batch)[["archivo", "total", "peq", "med", "gra"]]
        df_lote.columns = ["Imagen", "Total", "Pequeños", "Medianos", "Grandes"]
        st.dataframe(df_lote, use_container_width=True, hide_index=True)
    else:
        st.info("Sube tus fotos arriba para detectar pernos, clasificarlos por tamaño y enviarlos a Supabase.")

# ==============================================================================
# PESTAÑA 2: DASHBOARD HISTÓRICO DESDE SUPABASE
# ==============================================================================
with tab_dashboard:
    if supabase is None:
        st.warning("⚠️ Configura `SUPABASE_URL` y `SUPABASE_KEY` en los Secrets de Streamlit para activar el Dashboard.")
    else:
        col_ref, _ = st.columns([1, 4])
        with col_ref:
            if st.button("🔄 Actualizar datos"):
                st.rerun()

        try:
            resp_insp = supabase.table("inspecciones_lote").select("*").order("created_at", desc=True).execute()
            resp_pernos = supabase.table("detalle_pernos").select("*").execute()
        except Exception as exc:
            st.error(
                f"No se pudo conectar con Supabase. Verifica que `SUPABASE_URL` no tenga espacios y "
                f"que tu proyecto en Supabase esté activo (no pausado).\n\nDetalle técnico: {exc}"
            )
            st.stop()

        df_insp = pd.DataFrame(resp_insp.data)
        df_pernos = pd.DataFrame(resp_pernos.data)

        if df_insp.empty:
            st.info("Aún no hay inspecciones guardadas en Supabase. Analiza un lote en la pestaña 1 y guárdalo.")
        else:
            lotes_disp = ["Todos"] + sorted(df_insp["lote_nombre"].unique().tolist())
            lote_filtro = st.selectbox("Filtrar por lote:", lotes_disp)

            if lote_filtro != "Todos":
                df_insp_f = df_insp[df_insp["lote_nombre"] == lote_filtro].copy()
                ids_validos = set(df_insp_f["id"])
                df_pernos_f = df_pernos[df_pernos["inspeccion_id"].isin(ids_validos)].copy() if not df_pernos.empty else pd.DataFrame()
            else:
                df_insp_f = df_insp.copy()
                df_pernos_f = df_pernos.copy()

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Imágenes Procesadas", len(df_insp_f))
            k2.metric("Total Pernos Registrados", int(df_insp_f["total_pernos"].sum()))
            k3.metric("🔵 Total Pequeños", int(df_insp_f["pequenos"].sum()))
            k4.metric("🟠 Total Medianos", int(df_insp_f["medianos"].sum()))
            k5.metric("🟢 Total Grandes", int(df_insp_f["grandes"].sum()))

            st.divider()

            g1, g2 = st.columns(2)
            with g1:
                df_pie = pd.DataFrame({
                    "Tamaño": ["Pequeño", "Mediano", "Grande"],
                    "Cantidad": [
                        int(df_insp_f["pequenos"].sum()),
                        int(df_insp_f["medianos"].sum()),
                        int(df_insp_f["grandes"].sum())
                    ]
                })
                fig_pie = px.pie(
                    df_pie, names="Tamaño", values="Cantidad",
                    title="Distribución Total por Tamaño de Perno",
                    color="Tamaño",
                    color_discrete_map={"Pequeño": "#00b4ff", "Mediano": "#ff9900", "Grande": "#00cc44"},
                    hole=0.4
                )
                st.plotly_chart(fig_pie, use_container_width=True)

            with g2:
                df_bar = df_insp_f.melt(
                    id_vars=["imagen_nombre", "lote_nombre"],
                    value_vars=["pequenos", "medianos", "grandes"],
                    var_name="Categoría",
                    value_name="Cantidad"
                )
                df_bar["Categoría"] = df_bar["Categoría"].replace({
                    "pequenos": "Pequeño", "medianos": "Mediano", "grandes": "Grande"
                })
                fig_bar = px.bar(
                    df_bar, x="imagen_nombre", y="Cantidad", color="Categoría",
                    title="Conteo Clasificado por Imagen",
                    color_discrete_map={"Pequeño": "#00b4ff", "Mediano": "#ff9900", "Grande": "#00cc44"},
                    barmode="group"
                )
                st.plotly_chart(fig_bar, use_container_width=True)

            if not df_pernos_f.empty:
                fig_hist = px.histogram(
                    df_pernos_f, x="largo_px", color="clase", nbins=20,
                    title="Distribución de Largos Detectados (px)",
                    labels={"largo_px": "Largo del perno (px)", "clase": "Clasificación"},
                    color_discrete_map={"Pequeño": "#00b4ff", "Mediano": "#ff9900", "Grande": "#00cc44"}
                )
                st.plotly_chart(fig_hist, use_container_width=True)

            st.subheader("📋 Registro Histórico de Inspecciones")
            df_mostrar = df_insp_f[
                ["created_at", "lote_nombre", "imagen_nombre", "total_pernos", "pequenos", "medianos", "grandes", "umbral"]
            ]
            st.dataframe(df_mostrar, use_container_width=True, hide_index=True)

            csv_bytes = df_mostrar.to_csv(index=False, sep=";").encode("utf-8-sig")
            st.download_button(
                "📥 Descargar Historial en CSV (Excel)",
                data=csv_bytes,
                file_name="historial_pernos_supabase.csv",
                mime="text/csv"
            )
