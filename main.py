%%writefile app_gradio.py
import os
import io
import re
import requests
import pdfplumber
import pytesseract
import fitz  # PyMuPDF
from PyPDF2 import PdfReader, PdfWriter
from PyPDF2.generic import NameObject, BooleanObject
from pdf2image import convert_from_bytes
import gradio as gr
import json, time, base64, tempfile
from io import BytesIO
import requests, fitz, pycountry
from bs4 import BeautifulSoup
from urllib.parse import urljoin, quote_plus
from dotenv import load_dotenv
from groq import Groq
import ast

# Load environment variables (for API keys if stored in .env)
load_dotenv()

# --- API Keys and Models (replace placeholders if needed) ---
# IMPORTANT: For production, use secure environment variables. For Colab, direct assignment
# as per your original script is used here for simplicity.
GROQ_API_KEY = "" # Replace with your GROQ API key
SERPER_API_KEY = "" # Replace with your SERPER API key

client = Groq(api_key=GROQ_API_KEY)
groq_client = Groq(api_key=GROQ_API_KEY)
MODEL = "llama3-8b-8192"

# --- Helper Functions (Mostly unchanged from your original script) ---

def classify_query_mode(query: str) -> int:
    if not GROQ_API_KEY:
        return 0
    prompt = (
        "You are a classifier. Output **only** the single digit 0 or 1:\n"
        "0 → the query is explicitly about Pakistani tax forms, filing, "
        "deductions, or other tax-assistant topics.\n"
        "1 → any other type of conversational request.\n\n"
        f"User query:\n{query}\n\nAnswer:"
    )
    try:
        completion = groq_client.chat.completions.create(
            model="llama3-8b-8192",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=1,
        )
        result = completion.choices[0].message.content.strip()
        return 0 if result.startswith("0") else 1
    except Exception:
        return 0

def serper_search(query):
    url = "https://google.serper.dev/search"
    country_domain = "site:.gov.pk OR site:.fbr.gov.pk"
    search_query = f"{query} tax form {country_domain} filetype:pdf"
    data = {"q": search_query, "gl": "pk", "hl": "en"}
    try:
        if not SERPER_API_KEY:
            return [], "SERPER API key not found. Search disabled."
        headers = {"X-API-KEY": SERPER_API_KEY}
        r = requests.post(url, json=data, headers=headers, timeout=15)
        if r.status_code == 200:
            return r.json().get("organic", []), None
        return [], f"Search error: {r.status_code}"
    except Exception as e:
        return [], f"Search failed: {e}"

def fallback_search(query):
    try:
        country_code = "pk" # Hardcoding for Pakistan as per previous context
        country_name = next((country.name for country in pycountry.countries if country.alpha_2.lower() == country_code.lower()), "")
        search_query = quote_plus(f"{query} {country_name} tax form pdf")
        url = f"https://ddg-api.herokuapp.com/search?query={search_query}&limit=5"
        response = requests.get(url)
        if response.status_code == 200:
            results = response.json()
            formatted_results = []
            for result in results:
                formatted_results.append({
                    "title": result.get("title", ""),
                    "link": result.get("link", ""),
                    "snippet": result.get("snippet", "")
                })
            return formatted_results, None
        return [], f"Fallback search error: {response.status_code}"
    except Exception as e:
        return [], f"Fallback search failed: {str(e)}"

def analyze_search_results(results, query):
    if not GROQ_API_KEY:
        return None, "LLM API key not found. Analysis disabled."

    try:
        results_text = json.dumps(results[:5], indent=2)
        prompt = f"""
        I'm looking the tax forms for Pakistan".

        Here are search results:
        {results_text}

        Please analyze these results and tell me:
        1. Which result is most likely the official tax form I need?
        2. Is this result from an official government source?
        3. What specific form number or name should I be looking for?
        4. Any additional forms I might need based on this search intent?

        Format your response as JSON with the following keys:
        {{
          "best_result_index": 0-4 or -1,
          "is_official": true/false,
          "form_name": "",
          "form_description": "",
          "additional_forms": ["FormA", "FormB", ...],
          "action_recommendation": "short summary of next steps for user"
        }}
        """
        completion = groq_client.chat.completions.create(
            model="llama3-8b-8192",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=800
        )
        try:
            analysis = json.loads(completion.choices[0].message.content)
            return analysis, None
        except json.JSONDecodeError:
            return None, "Failed to parse LLM analysis."
    except Exception as e:
        return None, f"LLM analysis failed: {str(e)}"

def fetch_pdf(url):
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }
        r = requests.get(url, headers=headers, timeout=15)
        if r.status_code == 200:
            if 'application/pdf' in r.headers.get('Content-Type', ''):
                return BytesIO(r.content), "Successfully retrieved PDF!", "PDF"
            else:
                pdf_url = find_pdf_in_html_page(url, r.text)
                if pdf_url:
                    return fetch_pdf(pdf_url) # Recursive call
                else:
                    return None, "No PDF links found on the page or URL doesn't point directly to a PDF.", "NoPDF"
        else:
            return None, f"Failed to retrieve URL: {r.status_code}", "NoPDF"
    except Exception as e:
        return None, f"Error fetching PDF: {str(e)}", "NoPDF"

def find_pdf_in_html_page(url, html_content=None):
    try:
        if not html_content:
            r = requests.get(url, timeout=10)
            html_content = r.text

        soup = BeautifulSoup(html_content, "html.parser")
        pdf_links = []
        for link in soup.find_all('a', href=True):
            href = link['href']
            if href.lower().endswith('.pdf'):
                full_url = href if href.startswith("http") else urljoin(url, href)
                pdf_links.append((full_url, link.text.strip()))

        for link_url, link_text in pdf_links:
            combined_text = (link_url + " " + link_text).lower()
            if any(keyword in combined_text for keyword in ["tax", "form", "return", "income"]):
                return link_url

        if pdf_links:
            return pdf_links[0][0] # Return first PDF if no specific one found
        return None
    except Exception:
        return None

def tax_agent_response(user_query, tax_form_type=None, form_fields=None):
    if not GROQ_API_KEY:
        return "I need an LLM API key to provide detailed assistance. Please upload a PDF or search for forms directly."

    try:
        context = f"The user is asking about Pakistani tax: '{user_query}'\n"
        if tax_form_type:
            context += f"They previously selected tax form type: {tax_form_type}\n"
        if form_fields and len(form_fields) > 0:
            fields_sample = ", ".join([f for f in form_fields[:5]])
            context += f"They are looking at a form with fields including: {fields_sample}\n"

        context += """
        Pakistan tax information:
        - FBR (Federal Board of Revenue) is the main tax authority
        - Common tax forms include income tax returns, sales tax returns, and withholding tax statements
        - The tax year in Pakistan typically runs from July to June
        - NTN (National Tax Number) is required for filing taxes in Pakistan
        """

        prompt = f"""
        {context}

        As a LifePilot Tax Agent specialized in Pakistani taxation, provide a helpful response to their query.
        If they are asking about which tax form they need, explain the options and help them decide.
        If they are asking about how to fill a specific field, provide guidance.
        If they need information about tax filing deadlines or procedures, provide accurate information.

        Your response should be:
        1. Conversational and helpful
        2. Specific to Pakistan's tax system
        3. Brief but informative
        """
        completion = groq_client.chat.completions.create(
            model="llama3-8b-8192",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=800
        )
        return completion.choices[0].message.content
    except Exception as e:
        return f"I encountered an error while processing your question: {str(e)}"

def recommend_tax_form_type(user_query):
    if not GROQ_API_KEY:
        return ["Income Tax Return", "Sales Tax Return", "Withholding Tax Statement"]
    try:
        prompt = f"""
        The user is asking about Pakistani taxes: "{user_query}"

        Based on their query, which of these Pakistani tax form types would be most relevant?
        - Income Tax Return
        - Sales Tax Return
        - Withholding Tax Statement
        - Property Tax
        - Customs Duty
        - Advance Tax
        - Wealth Statement

        Return only the names of the top 3 most relevant form types as a JSON array:
        ["Form Type 1", "Form Type 2", "Form Type 3"]
        """
        completion = groq_client.chat.completions.create(
            model="llama3-8b-8192",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=100
        )
        try:
            return json.loads(completion.choices[0].message.content)
        except json.JSONDecodeError:
            return ["Income Tax Return", "Sales Tax Return", "Withholding Tax Statement"]
    except Exception:
        return ["Income Tax Return", "Sales Tax Return", "Withholding Tax Statement"]

def extract_text_from_pdf(file_path):
    with pdfplumber.open(file_path) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages)

def extract_text_with_ocr(file_path):
    images = convert_from_bytes(open(file_path, "rb").read())
    return "\n".join(pytesseract.image_to_string(img) for img in images)

def extract_labels_from_text(file_path):
    labels = set()
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            for line in text.splitlines():
                matches = re.findall(r"(?:\d+\.\s*)?([A-Za-z\s\/\(\)]+):", line)
                for match in matches:
                    clean = match.strip()
                    if len(clean) > 1:
                        labels.add(clean)
    return list(labels)

def extract_all_fields_from_text(text):
    data = {}
    for line in text.splitlines():
        line = line.strip("• ").strip()
        if not line:
            continue

        match_colon = re.match(r"^([A-Za-z\s\/\(\)\[\]\-\.]+?)[:：]\s*(.+)$", line)
        if match_colon:
            label = match_colon.group(1).strip()
            value = match_colon.group(2).strip()
            data[label] = value
            continue

        match_dots = re.match(r"^([A-Za-z\s\/\(\)\[\]\-\.]+?)\s*[\.\-]{2,}\s*(.+)$", line)
        if match_dots:
            label = match_dots.group(1).strip()
            value = match_dots.group(2).strip()
            data[label] = value
            continue

        words = line.split()
        found = False
        for i in reversed(range(1, min(5, len(words)))):
            label_candidate = " ".join(words[:i])
            value_candidate = " ".join(words[i:])
            if len(label_candidate) > 1 and len(value_candidate) > 1:
                data[label_candidate] = value_candidate
                found = True
                break
    return data

def get_field_mapping_from_llm(form_fields, user_data):
    if not GROQ_API_KEY:
        return {}, "LLM API key missing for field mapping."
    prompt = f"""
You are a form-filling assistant. Match the FORM FIELD NAMES with the closest values from USER DATA.

FORM FIELDS:
{form_fields}

USER DATA (key-value pairs):
{user_data}

Return a Python dict that maps each FORM FIELD to:
- The best matching USER DATA field name, or
- A Python expression using user fields (e.g., "First Name + ' ' + Last Name"), or
- `None` if no match is found.

Example:
{{
  "Name of Candidate": "Full Name",
  "Cell No": "Phone Number",
  "CNIC No": "CNIC",
  ...
}}
"""
    try:
        response = groq_client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "You are a form-matching assistant."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2
        )
        content = response.choices[0].message.content.strip()

        match = re.search(r"\{.*\}", content, re.DOTALL)
        if match:
            dict_str = match.group(0)
            try:
                field_mapping = ast.literal_eval(dict_str)
                return field_mapping, None
            except Exception as e:
                return {}, f"Error parsing LLM dictionary: {e}"
        else:
            return {}, "No dictionary found in LLM response for field mapping."
    except Exception as e:
        return {}, f"LLM field mapping failed: {e}"

def reconstruct_user_data(field_mapping, raw_user_data):
    final_data = {}
    for form_field, user_key_expr in field_mapping.items():
        if user_key_expr is None:
            continue
        try:
            if isinstance(user_key_expr, str) and '+' in user_key_expr:
                parts = [p.strip().strip("'\"") for p in user_key_expr.split('+')]
                assembled_value = []
                for part in parts:
                    if part in raw_user_data:
                        assembled_value.append(str(raw_user_data[part]))
                    else:
                        assembled_value.append(part)
                value = "".join(assembled_value)
            else:
                value = raw_user_data.get(user_key_expr) if isinstance(user_key_expr, str) else None

        except Exception:
            value = raw_user_data.get(user_key_expr) if isinstance(user_key_expr, str) else None
        if value:
            final_data[form_field] = value
    return final_data

def extract_acroform_fields(reader):
    fields = reader.get_fields()
    return list(fields.keys()) if fields else []

def fill_pdf_acroform(template_bytes_io, user_data):
    reader = PdfReader(template_bytes_io)
    writer = PdfWriter()
    for page in reader.pages:
        writer.add_page(page)
    if writer.pages:
        writer.update_page_form_field_values(writer.pages[0], user_data)
    else:
        return None, "No pages found in the PDF to fill."

    writer._root_object.update({NameObject("/NeedAppearances"): BooleanObject(True)})
    output_stream = io.BytesIO()
    writer.write(output_stream)
    output_stream.seek(0)
    return output_stream.read(), "Form filled successfully (AcroForm)!"

def auto_fill_flat_pdf_smart(pdf_path, user_data):
    coords_map = {}
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            words = page.extract_words()
            lines = {}
            for w in words:
                line_key = round(w['top'], 1)
                lines.setdefault(line_key, []).append(w)

            for line_key in lines:
                lines[line_key].sort(key=lambda x: x['x0'])

            for label_key in user_data:
                found_label_on_page = False
                for line_top, line_words in lines.items():
                    line_text = " ".join(word['text'] for word in line_words)
                    if label_key.lower() in line_text.lower():
                        label_words_split = label_key.lower().split()
                        start_word_index = -1
                        for idx, word_dict in enumerate(line_words):
                            if word_dict['text'].lower() == label_words_split[0]:
                                match_full_label = True
                                for j in range(len(label_words_split)):
                                    if idx + j >= len(line_words) or \
                                       line_words[idx + j]['text'].lower() != label_words_split[j]:
                                        match_full_label = False
                                        break
                                if match_full_label:
                                    start_word_index = idx
                                    break
                        if start_word_index != -1:
                            label_word_obj = line_words[start_word_index + len(label_words_split) - 1]
                            label_x1 = label_word_obj['x1']
                            label_top = label_word_obj['top']
                            insert_x = label_x1 + 50
                            coords_map[label_key] = (i, insert_x, label_top)
                            found_label_on_page = True
                            break
                if found_label_on_page:
                    continue

    doc = fitz.open(pdf_path)
    for key, value in user_data.items():
        if key in coords_map:
            page_num, x, y = coords_map[key]
            page = doc[page_num]
            page.insert_text((x, y + 10), str(value), fontsize=10, fontname="helv", color=(0, 0, 0))
    output_buffer = BytesIO()
    doc.save(output_buffer)
    output_buffer.seek(0)
    return output_buffer.read(), "Form filled successfully (Flat PDF). Alignment may vary."


# --- Gradio UI Functions ---

def process_query(message, history, current_pdf_info, current_search_results):
    history = history or []
    history.append([message, None]) # Add user message to history

    # Initialize values for updates in case they aren't explicitly set in a branch
    pdf_preview_html = None
    form_fields_display_text = None
    search_accordion_visibility = gr.update(visible=False)
    form_filling_accordion_visibility = gr.update(visible=False)

    mode_int = classify_query_mode(message)
    agent_mode = "Assistant" if mode_int == 0 else "Chatbot"

    if agent_mode == "Chatbot":
        response = tax_agent_response(message)
        history[-1][1] = response
        # In chatbot mode, hide search and form filling sections
        return history, history, agent_mode, current_pdf_info, current_search_results, "", pdf_preview_html, form_fields_display_text, search_accordion_visibility, form_filling_accordion_visibility

    elif agent_mode == "Assistant":
        # Initial search
        search_res, search_err = serper_search(message)
        if not search_res:
            search_res, search_err = fallback_search(message)

        current_search_results = search_res # Update search results in state

        response_text = f"Switched to Tax Assistant Mode. "
        if search_err:
            response_text += f"\nError during search: {search_err}"

        search_output_md = ""
        analysis_data = None

        if current_search_results:
            analysis_data, analysis_err = analyze_search_results(current_search_results, message)
            if analysis_err:
                response_text += f"\nError during analysis: {analysis_err}"

            if analysis_data and analysis_data.get("best_result_index") != -1:
                best_idx = analysis_data["best_result_index"]
                selected_result = current_search_results[best_idx]
                response_text += (f"\nBased on my analysis, the most relevant form is likely: "
                                  f"[{selected_result['title']}]({selected_result['link']}).")
                if analysis_data.get("action_recommendation"):
                    response_text += f"\n*{analysis_data['action_recommendation']}*"

                # Update current_pdf_info state with selected link (for later download)
                current_pdf_info["selected_pdf_link"] = selected_result['link']
                current_pdf_info["selected_pdf_title"] = selected_result['title']

                search_output_md = (f"#### Found Relevant Form:\n"
                                    f"**[{selected_result['title']}]({selected_result['link']})**\n"
                                    f"{selected_result['snippet']}\n\n"
                                    f"Click 'Download and Analyze Selected Form' below to proceed.")

            else:
                response_text += "\nCould not identify a clear best result from the search. Displaying top results."
                search_output_md = "#### Top Search Results for Tax Forms:\n"
                for i, res in enumerate(current_search_results[:5]):
                    search_output_md += f"**{i+1}. [{res.get('title', 'Untitled')}]({res.get('link', '#')})**\n"
                    search_output_md += f"{res.get('snippet', 'No description available.')}\n\n"

                current_pdf_info["show_select_buttons"] = True # Flag for dynamic UI rendering (if needed)

            search_accordion_visibility = gr.update(visible=True) # Show search results if any
        else:
            search_accordion_visibility = gr.update(visible=False) # Hide if no search results

        history[-1][1] = response_text

        # Return updated state
        return history, history, agent_mode, current_pdf_info, current_search_results, search_output_md, pdf_preview_html, form_fields_display_text, search_accordion_visibility, form_filling_accordion_visibility

def download_selected_form(current_pdf_info, chat_history):
    if not current_pdf_info.get("selected_pdf_link"):
        chat_history.append([None, "Please select a form from the search results first."])
        return chat_history, current_pdf_info, None, None, gr.update(visible=False) # Keep form filling hidden

    link = current_pdf_info["selected_pdf_link"]
    title = current_pdf_info.get("selected_pdf_title", "Selected Form")
    chat_history.append([None, f"Downloading form: [{title}]({link})..."])

    pdf_file_obj, msg, pdf_status = fetch_pdf(link)

    # Initialize returns
    pdf_preview_html = None
    form_fields_text = None
    form_filling_accordion_visibility = gr.update(visible=False)

    if pdf_status == "PDF" and pdf_file_obj:
        # Create a temp file path for pdfplumber/fitz
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(pdf_file_obj.read())
            temp_pdf_path = tmp.name

        reader = PdfReader(temp_pdf_path)
        acro_fields = extract_acroform_fields(reader)

        if acro_fields:
            form_fields = acro_fields
            pdf_type = "AcroForm"
            chat_history.append([None, "Form downloaded and AcroForm fields detected!"])
        else:
            form_fields = extract_labels_from_text(temp_pdf_path)
            pdf_type = "Flat"
            chat_history.append([None, "Form downloaded. No AcroForm fields, attempting to detect labels for flat PDF filling."])

        current_pdf_info["pdf_bytes"] = open(temp_pdf_path, "rb").read() # Store raw bytes for later filling
        current_pdf_info["form_fields"] = form_fields
        current_pdf_info["pdf_type"] = pdf_type
        current_pdf_info["temp_pdf_path"] = temp_pdf_path # Store path for flat PDF filling

        pdf_preview_html = f'<iframe src="data:application/pdf;base64,{base64.b64encode(current_pdf_info["pdf_bytes"]).decode("utf-8")}" width="100%" height="600px" type="application/pdf"></iframe>'
        form_fields_text = "\n".join(form_fields)
        form_filling_accordion_visibility = gr.update(visible=True)

    else:
        chat_history.append([None, f"Error downloading PDF: {msg}"])
        current_pdf_info["pdf_bytes"] = None
        current_pdf_info["form_fields"] = []
        current_pdf_info["pdf_type"] = None
        current_pdf_info["temp_pdf_path"] = None
        form_filling_accordion_visibility = gr.update(visible=False)

    return chat_history, current_pdf_info, pdf_preview_html, form_fields_text, form_filling_accordion_visibility

def upload_form_file(file_obj, chat_history):
    if file_obj is None:
        chat_history.append([None, "Please upload a PDF file."])
        return chat_history, gr.update(value=None), None, None, gr.update(visible=False)

    pdf_path = file_obj.name # Gradio passes temp file path
    chat_history.append([None, "Analyzing uploaded PDF..."])

    reader = PdfReader(pdf_path)
    acro_fields = extract_acroform_fields(reader)

    current_pdf_info = {}
    pdf_preview_html = None
    form_fields_text = None
    form_filling_accordion_visibility = gr.update(visible=False)

    if acro_fields:
        form_fields = acro_fields
        pdf_type = "AcroForm"
        chat_history.append([None, "Uploaded PDF analyzed. AcroForm fields detected!"])
    else:
        form_fields = extract_labels_from_text(pdf_path)
        pdf_type = "Flat"
        chat_history.append([None, "Uploaded PDF analyzed. No AcroForm fields, attempting to detect labels for flat PDF filling."])

    current_pdf_info["pdf_bytes"] = open(pdf_path, "rb").read()
    current_pdf_info["form_fields"] = form_fields
    current_pdf_info["pdf_type"] = pdf_type
    current_pdf_info["temp_pdf_path"] = pdf_path # Store path for flat PDF filling

    pdf_preview_html = f'<iframe src="data:application/pdf;base64,{base64.b64encode(current_pdf_info["pdf_bytes"]).decode("utf-8")}" width="100%" height="600px" type="application/pdf"></iframe>'
    form_fields_text = "\n".join(form_fields)
    form_filling_accordion_visibility = gr.update(visible=True)

    return chat_history, current_pdf_info, pdf_preview_html, form_fields_text, form_filling_accordion_visibility

def handle_data_upload_and_map(data_file_obj, current_pdf_info, chat_history):
    if data_file_obj is None:
        chat_history.append([None, "Please upload a PDF document with your information."])
        return chat_history, current_pdf_info, "No document uploaded.", None, None

    data_pdf_path = data_file_obj.name
    chat_history.append([None, "Extracting information from your uploaded document..."])

    user_text = extract_text_from_pdf(data_pdf_path)
    if not user_text.strip():
        user_text = extract_text_with_ocr(data_pdf_path)
        if not user_text.strip():
            chat_history.append([None, "Could not extract text from your document. OCR also failed. Please try a different document or manual entry."])
            return chat_history, current_pdf_info, "No text extracted.", None, None

    raw_user_data = extract_all_fields_from_text(user_text)

    extracted_text_display_val = user_text
    raw_extracted_data_display_val = json.dumps(raw_user_data, indent=2)
    final_mapped_data_display_val = None

    if raw_user_data and current_pdf_info.get("form_fields"):
        chat_history.append([None, "Matching fields with your data (using LLM)..."])
        field_mapping, map_error = get_field_mapping_from_llm(current_pdf_info["form_fields"], raw_user_data)
        if map_error:
             chat_history.append([None, f"LLM mapping error: {map_error}"])
             return chat_history, current_pdf_info, extracted_text_display_val, raw_extracted_data_display_val, final_mapped_data_display_val

        final_user_data = reconstruct_user_data(field_mapping, raw_user_data)
        chat_history.append([None, "Data extracted and mapped! Review the final data below."])

        current_pdf_info["final_user_data"] = final_user_data # Store final data in state
        final_mapped_data_display_val = json.dumps(final_user_data, indent=2)

    else:
        chat_history.append([None, "No structured data could be extracted or no form fields detected in the primary PDF."])

    return chat_history, current_pdf_info, extracted_text_display_val, raw_extracted_data_display_val, final_mapped_data_display_val

def fill_form(manual_data_json, current_pdf_info, chat_history):
    if not current_pdf_info.get("pdf_bytes"):
        chat_history.append([None, "Please download or upload a form first."])
        return chat_history, None

    user_data = {}
    if manual_data_json:
        try:
            manual_data = json.loads(manual_data_json)
            # Ensure keys match form_fields, potentially map
            if current_pdf_info.get("form_fields"):
                field_mapping, map_error = get_field_mapping_from_llm(current_pdf_info["form_fields"], manual_data)
                if map_error:
                     chat_history.append([None, f"LLM mapping error for manual data: {map_error}"])
                     return chat_history, None
                user_data = reconstruct_user_data(field_mapping, manual_data)
            else:
                user_data = manual_data # If no form fields detected, use data as is
            chat_history.append([None, "Using manually entered data."])
        except json.JSONDecodeError:
            chat_history.append([None, "Invalid JSON for manual data. Please enter valid JSON."])
            return chat_history, None
    elif current_pdf_info.get("final_user_data"):
        user_data = current_pdf_info["final_user_data"]
        chat_history.append([None, "Using data extracted from uploaded document."])
    else:
        chat_history.append([None, "No data provided to fill the form. Please enter manually or upload a document."])
        return chat_history, None

    if not user_data:
        chat_history.append([None, "No valid data to fill the form."])
        return chat_history, None

    filled_pdf_bytes = None
    status_message = "Failed to fill the form."

    if current_pdf_info["pdf_type"] == "AcroForm":
        filled_pdf_bytes, status_message = fill_pdf_acroform(io.BytesIO(current_pdf_info["pdf_bytes"]), user_data)
    elif current_pdf_info["pdf_type"] == "Flat" and current_pdf_info.get("temp_pdf_path"):
        filled_pdf_bytes, status_message = auto_fill_flat_pdf_smart(current_pdf_info["temp_pdf_path"], user_data)
    else:
        status_message = "Cannot fill form: PDF type unknown or temporary path missing."

    chat_history.append([None, status_message])

    if filled_pdf_bytes:
        # Create a BytesIO object for Gradio's gr.File output
        output_file = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
        output_file.write(filled_pdf_bytes)
        output_file.close()
        return chat_history, output_file.name
    else:
        return chat_history, None

# --- Gradio Interface Layout ---

with gr.Blocks(theme=gr.themes.Soft(), title="LifePilot Tax & Form Assistant") as demo:
    gr.Markdown("# 🇵🇰 LifePilot Tax & Form Assistant")
    gr.Markdown("Ask a question, find tax forms, and auto-fill them.")

    # State variables
    # current_pdf_info will store: pdf_bytes, form_fields, pdf_type, selected_pdf_link, selected_pdf_title, temp_pdf_path, final_user_data
    current_pdf_info = gr.State({})
    current_search_results = gr.State([])

    # Declare accordion components upfront so they are defined before use in button clicks
    search_accordion = gr.Accordion("Search Results & Form Selection", open=False, visible=False)
    form_filling_accordion = gr.Accordion("PDF Preview & Form Filling", open=False, visible=False)

    # Declare content components upfront so they are defined before use as outputs
    search_results_md = gr.Markdown()
    pdf_preview = gr.HTML(value="Upload or select a PDF to preview it here.", elem_id="pdf_preview_frame")
    form_fields_display = gr.Textbox(label="Fields (AcroForm or Detected Labels)", interactive=False, lines=10)

    with gr.Row():
        with gr.Column(scale=1):
            with gr.Accordion("Settings & Information", open=True):
                gr.Markdown("This assistant helps with Pakistani tax forms and general queries.")
                agent_mode_display = gr.Markdown("**Agent Mode:** Chatbot")
                gr.Markdown("---")
                gr.Markdown("Developed using Gradio, Groq (Llama-3), Serper API, PyPDF2, pdfplumber, PyMuPDF, and pytesseract.")
                gr.Markdown("For educational and demonstration purposes only. Consult a tax professional for actual tax advice.")

            with gr.Accordion("Upload a PDF Form Directly", open=False):
                upload_form_btn = gr.File(label="Upload a PDF Form", type="filepath", file_types=[".pdf"])
                upload_form_status = gr.Markdown()
                upload_form_btn.upload(
                    upload_form_file,
                    [upload_form_btn, gr.State([])], # Pass a placeholder for chat_history initially, it will be updated by return
                    [gr.Chatbot(), current_pdf_info, pdf_preview, form_fields_display, form_filling_accordion]
                )

        with gr.Column(scale=2):
            chatbot = gr.Chatbot(height=400, label="Conversation History")
            msg = gr.Textbox(label="Your Query", placeholder="How can I assist you today? (e.g., Which form do I need for FBR tax registration?)")

            with gr.Row():
                clear_btn = gr.Button("Clear Chat")
                send_btn = gr.Button("Send Message")

            send_btn.click(
                process_query,
                inputs=[msg, chatbot, current_pdf_info, current_search_results],
                outputs=[
                    chatbot, gr.State([]), # Output for the chatbot component itself, and for the internal chat_history state
                    agent_mode_display,
                    current_pdf_info,
                    current_search_results,
                    search_results_md, # For search results markdown
                    pdf_preview, # For PDF preview HTML
                    form_fields_display, # For form fields textbox
                    search_accordion, # For search accordion visibility
                    form_filling_accordion # For form filling accordion visibility
                ]
            ).then(lambda: gr.update(value=""), None, msg) # Clear query input after sending

            clear_btn.click(
                lambda: ([], [], "Chatbot", {}, [], "", None, None, gr.update(visible=False), gr.update(visible=False)),
                None,
                [chatbot, gr.State([]), agent_mode_display, current_pdf_info, current_search_results, search_results_md, pdf_preview, form_fields_display, search_accordion, form_filling_accordion]
            )


    # The actual UI content for the accordions now uses the pre-declared variables
    with search_accordion:
        # search_results_md is already declared above
        download_selected_form_btn = gr.Button("Download and Analyze Selected Form")
        download_selected_form_btn.click(
            download_selected_form,
            inputs=[current_pdf_info, gr.State([])], # Pass placeholder for chat_history
            outputs=[chatbot, current_pdf_info, pdf_preview, form_fields_display, form_filling_accordion]
        )

    with form_filling_accordion:
        with gr.Row():
            with gr.Column():
                gr.Markdown("#### PDF Preview")
                # pdf_preview is already declared above
            with gr.Column():
                gr.Markdown("#### Detected Form Fields")
                # form_fields_display is already declared above

        gr.Markdown("---")
        gr.Markdown("### Provide Data to Fill the Form")
        data_method_radio = gr.Radio(["Manual Entry (JSON)", "Upload Data Document (PDF)"], label="Choose Data Entry Method", value="Manual Entry (JSON)")

        with gr.Group() as manual_data_group:
            manual_data_input = gr.Code(label="Enter Data (JSON)", value="{\n  \"Name\": \"John Doe\",\n  \"Email\": \"john.doe@example.com\"\n}", language="json", lines=10)

        with gr.Group(visible=False) as upload_data_group:
            upload_data_file_input = gr.File(label="Upload PDF with your Information", type="filepath", file_types=[".pdf"])
            extracted_text_display = gr.Textbox(label="Extracted Text from Data Document", lines=5, interactive=False)
            raw_extracted_data_display = gr.Code(label="Raw Extracted Data", language="json", interactive=False)
            final_mapped_data_display = gr.Code(label="Final Mapped Data for Form", language="json", interactive=False)

            upload_data_file_input.upload(
                handle_data_upload_and_map,
                inputs=[upload_data_file_input, current_pdf_info, gr.State([])], # Pass placeholder for chat_history
                outputs=[chatbot, current_pdf_info, extracted_text_display, raw_extracted_data_display, final_mapped_data_display]
            )

        data_method_radio.change(
            lambda x: (gr.update(visible=x=="Manual Entry (JSON)"), gr.update(visible=x=="Upload Data Document (PDF)")),
            inputs=data_method_radio,
            outputs=[manual_data_group, upload_data_group]
        )

        fill_form_btn = gr.Button("Fill Form")
        filled_form_output = gr.File(label="Download Filled Form")

        fill_form_btn.click(
            fill_form,
            inputs=[manual_data_input, current_pdf_info, gr.State([])], # Pass placeholder for chat_history
            outputs=[chatbot, filled_form_output]
        )

# Launch the Gradio app
demo.launch(debug=True, share=True)
