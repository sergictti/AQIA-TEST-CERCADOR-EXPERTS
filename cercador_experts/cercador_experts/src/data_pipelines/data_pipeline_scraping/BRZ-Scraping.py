# Databricks notebook source
# MAGIC %md
# MAGIC This notebook must be fully modified before reuse. It currently performs scraping from a specific Generalitat website and is tailored to that particular source. For this reason, it is not recommended to reuse it as-is.
# MAGIC
# MAGIC If you want to revive or reuse this pipeline, the entire notebook should be rewritten to adapt the data ingestion process to the new source. The final output of the notebook should be a Delta table, which will be used as the dataset for the rest of the pipeline.

# COMMAND ----------

import requests
import json
import time
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from pathlib import Path


# COMMAND ----------

# Data location
dbutils.widgets.text("catalog", "", label="Catalog")
dbutils.widgets.text("schema_brz", "", label="Schema Bronze")
dbutils.widgets.text("table_brz", "", label="Table Bronze")

uc_catalog_name = dbutils.widgets.get("catalog")
uc_schema_brz_name = dbutils.widgets.get("schema_brz")
uc_table_brz_name = dbutils.widgets.get("table_brz")


# COMMAND ----------

def create_schema_if_not_exists(catalog: str, schema: str):
    spark.sql(f"""
        CREATE SCHEMA IF NOT EXISTS `{catalog}`.`{schema}`
    """)

# COMMAND ----------

create_schema_if_not_exists(uc_catalog_name,uc_schema_brz_name)

# COMMAND ----------

# -------------------------------
# UTILS (Final Version)
# -------------------------------
import re
from bs4 import Comment
from bs4.element import NavigableString, Tag

def is_subpage(parent_url, candidate_url):
    try:
        parent_path = urlparse(parent_url).path.rstrip("/")
        candidate_path = urlparse(candidate_url).path.rstrip("/")
        return (
            candidate_path.startswith(parent_path)
            and candidate_path != parent_path
        )
    except:
        return False

def extract_outgoing_links(content_div, base_url):
    """
    Extracts all links (<a>) from a div to save as metadata.
    """
    outgoing_internal_links = []
    outgoing_external_links = []

    if not content_div:
        return {"internal": [], "external": []}

    for a in content_div.find_all("a", href=True):
        title_span = a.find("span", class_="list-group-item-wrapper-content")
        text = title_span.get_text(strip=True) if title_span else a.get_text(strip=True)

        href = a["href"]
        full_url = urljoin(base_url, href)

        link_data = {"anchor_text": text, "url": full_url}

        if full_url.startswith(base_url):
            outgoing_internal_links.append(link_data)
        else:
            outgoing_external_links.append(link_data)

    return {
        "internal": outgoing_internal_links,
        "external": outgoing_external_links
    }

def get_formatted_text(element, base_url, list_depth=0):
    """
    Recursively extracts text while preserving formatting.
    Ignores comments (like the carousel check).
    """
    if not element:
        return ""
    
    # 0. Ignore HTML Comments (Fix for "Comprobamos si esta activado...")
    if isinstance(element, Comment):
        return ""

    # 1. Handle Text Nodes
    if isinstance(element, NavigableString):
        text = str(element)
        return re.sub(r'\s+', ' ', text)

    # 2. Handle Elements (Tags)
    
    # --- A. Inline Elements (No newlines) ---
    if element.name == 'a' and element.has_attr('href'):
        link_text = "".join(get_formatted_text(child, base_url, list_depth) for child in element.children).strip()
        full_url = urljoin(base_url, element['href'])
        return f"{link_text} ({full_url})" if link_text else ""
    
    if element.name in ['b', 'strong', 'i', 'em', 'span']:
        return "".join(get_formatted_text(child, base_url, list_depth) for child in element.children)

    # --- B. Block Elements (Newlines and Structure) ---
    
    if element.name == 'br':
        return "\n"

    if element.name == 'li':
        indent = "  " * list_depth 
        bullet = "• "
        content = "".join(get_formatted_text(child, base_url, list_depth) for child in element.children).strip()
        # Prepend newline to separate from previous item
        return f"\n{indent}{bullet}{content}"

    if element.name in ['ul', 'ol']:
        new_depth = list_depth + 1 if element.find_parent('li') else list_depth
        content = "".join(get_formatted_text(child, base_url, new_depth) for child in element.children)
        # FIX: Append DOUBLE newline after list closes to separate from next paragraph
        return f"{content}\n\n"

    if element.name in ['p', 'div', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6']:
        content = "".join(get_formatted_text(child, base_url, list_depth) for child in element.children).strip()
        if not content: return ""
        # Append double newline for paragraphs to separate blocks clearly
        return f"{content}\n\n"

    # Default fallback
    return "".join(get_formatted_text(child, base_url, list_depth) for child in element.children)


def scrape_page(page):
    response = requests.get(page["page_url"])
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")

    documents = []

    # ---------------------------------------------------------
    # PART 1: Scrape the Main Body ("principal-body")
    # ---------------------------------------------------------
    main_body_div = soup.find("div", attrs={"data-crawling": "principal-body"})
    if not main_body_div:
        main_body_div = soup.find("div", class_="entradeta__wrapper")

    if main_body_div:
        outgoing_links = extract_outgoing_links(main_body_div, base_url)
        content = get_formatted_text(main_body_div, base_url).strip()
        
        # Explicit check to remove technical noise if it leaked through
        if "Comprobamos si esta activado el modo carrusel" in content:
            content = ""

        if len(content) > 10: 
            subpage_urls = [l["url"] for l in outgoing_links["internal"] if is_subpage(page["page_url"], l["url"])]

            documents.append({
                "page_title": page["page_title"],
                "page_url": page["page_url"],
                "section": "Introducció",
                "content": content,
                "outgoing_links": outgoing_links,
                "subpage_urls": subpage_urls
            })

    # ---------------------------------------------------------
    # PART 2: Scrape the Blocks (Text AND Documents)
    # ---------------------------------------------------------
    blocks = soup.find_all("div", class_="blocs blocs-ancores")

    for block in blocks:
        h2 = block.find("h2")
        if not h2:
            continue

        section_title = h2.get_text(strip=True)
        content_containers = block.find_all("div", class_=["cos_bloc", "inform_relacionada"])
        
        if not content_containers:
            continue

        full_content_text = []
        full_links = {"internal": [], "external": []}

        for container in content_containers:
            classes = container.get("class", [])
            
            # 1. Extract Metadata
            links = extract_outgoing_links(container, base_url)
            full_links["internal"].extend(links["internal"])
            full_links["external"].extend(links["external"])

            # 2. Extract Content
            
            # --- Type A: PDF/Document List ---
            if "inform_relacionada" in classes:
                for item in container.find_all("span", class_="list-group-item-wrapper-content"):
                    text = item.get_text(strip=True)
                    parent_a = item.find_parent("a", href=True)
                    url_str = f" ({urljoin(base_url, parent_a['href'])})" if parent_a else ""
                    # Ensure newline after PDF item
                    full_content_text.append(f"• {text}{url_str} (PDF/Document)\n")
            
            # --- Type B: Standard Text ---
            else:
                formatted_text = get_formatted_text(container, base_url).strip()
                if formatted_text:
                    full_content_text.append(formatted_text)

        final_content = "\n".join(full_content_text).strip()

        # Fallback
        if len(final_content) < 5 and (full_links["internal"] or full_links["external"]):
             final_content = "Llistat de documents i enllaços disponibles (veure metadades)."

        if len(final_content) > 0 or full_links["internal"] or full_links["external"]:
            subpage_urls = [l["url"] for l in full_links["internal"] if is_subpage(page["page_url"], l["url"])]

            documents.append({
                "page_title": page["page_title"],
                "page_url": page["page_url"],
                "section": section_title,
                "content": final_content,
                "outgoing_links": full_links,
                "subpage_urls": subpage_urls
            })
        # ---------------------------------------------------------
        # FALLBACK: pages without blocs-ancores
        # ---------------------------------------------------------
        if not documents:

            body = soup.find("div", class_="field--name-body")

            if body:
                outgoing_links = extract_outgoing_links(body, base_url)
                content = get_formatted_text(body, base_url).strip()

                if len(content) > 10:
                    documents.append({
                        "page_title": page["page_title"],
                        "page_url": page["page_url"],
                        "section": "Contingut",
                        "content": content,
                        "outgoing_links": outgoing_links,
                        "subpage_urls": []
                    })

    return documents

# COMMAND ----------

base_url = "https://universitats.gencat.cat"
index_url = "https://universitats.gencat.cat/ca/preinscripcions/"

response = requests.get(index_url)
response.raise_for_status()
soup = BeautifulSoup(response.text, "html.parser")

pages = []

for item in soup.find_all("div", class_="distribuidora-item"):
    link_tag = item.find("a", class_="distribuidora-item-link")
    if not link_tag:
        continue

    page_url = urljoin(base_url, link_tag.get("href"))

    pages.append({
        "page_title": link_tag.get_text(strip=True),
        "page_url": page_url,
        "description": (
            item.find("p", class_="distribuidora-item-description-link")
            .get_text(strip=True)
            if item.find("p", class_="distribuidora-item-description-link")
            else ""
        )
    })

# COMMAND ----------

profiles_url = "https://universitats.gencat.cat/ca/acces-universitat/acces-segons-perfils-estudiants/"

response = requests.get(profiles_url)
response.raise_for_status()
soup = BeautifulSoup(response.text, "html.parser")

print("TOTAL LINKS A LA PÀGINA:", len(soup.find_all("a")))
print("="*60)

for a in soup.find_all("a", href=True):

    text = a.get_text(strip=True)
    href = a["href"]

    print("\n--- LINK TROBAT ---")
    print("TEXT :", text)
    print("HREF :", href)

    # veure què passa amb el filtre
    if not href.startswith(
    "/ca/acces-universitat/acces-segons-perfils-estudiants/"
    ):
        continue

    full_url = urljoin(base_url, href)

    print("✅ ACCEPTAT →", full_url)

    pages.append({
        "page_title": text,
        "page_url": full_url,
        "description": "Accés segons perfil"
    })

print("\nTOTAL PAGES AFEGIDES:", len(pages))

# COMMAND ----------

# -------------------------------
# ITERATE OVER PAGES
# -------------------------------
final_data = []
visited_urls = set()

for item in pages:

    url = item["page_url"]

    if url in visited_urls:
        print("⛔ DUPLICADA:", url)
        continue

    visited_urls.add(url)

    print(f"Scraping → {url}")

    try:
        docs = scrape_page(item)
        final_data.extend(docs)
        time.sleep(1)

    except Exception as e:
        print(f"Error a {url}: {e}")

# COMMAND ----------

df_final_data = spark.createDataFrame(final_data)
df_final_data.printSchema()

# COMMAND ----------

display(df_final_data)

# COMMAND ----------

from pyspark.sql.functions import concat_ws, col

df_final_data = df_final_data.withColumn(
    "content",
    concat_ws(
        "\n\n",
        col("page_title"),
        col("section"),
        col("content")
    )
)

# COMMAND ----------

df_final_data = df_final_data.drop("outgoing_links", "subpage_urls")

# COMMAND ----------

display(df_final_data)

# COMMAND ----------

from pyspark.sql import functions as F

# 1. Filtrem les files que NO són de calendari basant-nos en page_title
df_other = df_final_data.filter(F.col("page_title") != "Calendari")

# 2. Agrupem les de Calendari
df_cal = (
    df_final_data
    .filter(F.col("page_title") == "Calendari")
    .groupBy("page_title") # Ara agrupem pel títol correcte
    .agg(
        F.concat_ws("\n\n", F.collect_list("content")).alias("content"),
        F.first("page_url").alias("page_url"),
        # Si tens una columna 'section', l'afegim aquí també:
        F.first("section").alias("section") 
    )
)

# 3. Unim mantenint l'ordre de columnes original de df_other
df_final_data_2 = df_other.unionByName(df_cal.select(df_other.columns))

# Comprovació
df_final_data_2.filter(F.col("page_title") == "Calendari").show()

# COMMAND ----------

UC_path =f"{uc_catalog_name}.{uc_schema_brz_name}.{uc_table_brz_name}"

df_final_data_2.write.mode("overwrite").saveAsTable(UC_path)

# COMMAND ----------

display(df_final_data_2)

# COMMAND ----------

# =========================
# METADADES DE TAULA
# =========================
spark.sql(f"""
COMMENT ON TABLE {UC_path}
IS 'Contingut oficial de la preinscripció universitària a Catalunya (universitats.gencat.cat).
Inclou requisits, calendaris, documentació, notes de tall, quotes de reserva i vies d’accés.
Preparat per a ús en agents RAG informatius.'
""")

spark.sql(f"""
ALTER TABLE {UC_path}
SET TBLPROPERTIES (
  'data_domain' = 'educacio_universitaria',
  'data_source' = 'universitats.gencat.cat',
  'data_owner' = 'OAU',
  'language' = 'ca',
  'rag.enabled' = 'true',
  'rag.use_for_agents' = 'true',
  'rag.semantic_content' = 'true',
  'content_type' = 'web_informational',
  'quality.validated' = 'true',
  'legal.public_data' = 'true',
  'lineage.layer' = 'gld'
)
""")

# =========================
#  METADADES DE COLUMNES
# =========================
spark.sql(f"""
ALTER TABLE {UC_path}
ALTER COLUMN content
COMMENT 'Text informatiu complet extret del portal oficial. Columna principal per a RAG.'
""")

spark.sql(f"""
ALTER TABLE {UC_path}
ALTER COLUMN page_title
COMMENT 'Títol de la pàgina web original.(Calendari, Documentació, Notes de tall, etc.)'
""")

spark.sql(f"""
ALTER TABLE {UC_path}
ALTER COLUMN page_url
COMMENT 'URL oficial de la pàgina d’origen.'
""")

spark.sql(f"""
ALTER TABLE {UC_path}
ALTER COLUMN section
COMMENT 'Secció temàtica del contingut.'
""")