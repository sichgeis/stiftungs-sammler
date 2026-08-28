"""
Content processor for the Compressor module.
Handles document processing, prompt building, and response validation.
"""

import logging
from .config import TOKEN_CUTOFF, logger

class ContentProcessor:
    """Handles document processing, prompt building, and response validation."""
    
    def __init__(self, token_cutoff=None):
        """Initialize the content processor with token cutoff."""
        self.token_cutoff = token_cutoff or TOKEN_CUTOFF
    
    def prepare_documents(self, standard_results, foundation_name):
        """
        Prepare foundation documents for prompt creation.
        
        Args:
            standard_results (list): List of standard search results
            
        Returns:
            dict: Processed document data including text and stats
        """
        documents = []
        total_token_count = 0
        
        # Document separator tokens
        separator = "\n\n---\n\n"
        separator_token_count = 4  # Approximate token count for the separator
        
        included_count = 0
        skipped_count = 0
        
        for result in standard_results:
            if "content" in result and result["content"]:
                url = result.get("url", "No URL")
                token_count = result.get("token_count", 0)
                
                # Check if adding this document would exceed the token cutoff
                if documents and (total_token_count + token_count + separator_token_count > self.token_cutoff):
                    logger.info(f"Skipping content from {url} - adding would exceed token limit")
                    skipped_count += 1
                    continue
                elif not documents and (token_count > self.token_cutoff):
                    logger.info(f"Skipping content from {url} - token count exceeds cutoff")
                    skipped_count += 1
                    continue
                
                # Add document and update token count
                doc = f"Title: {result.get('title', 'Untitled')}\nURL: {url}\n\n{result['content']}"
                documents.append(doc)
                total_token_count += token_count
                if len(documents) > 1:  # Add separator tokens except for the first document
                    total_token_count += separator_token_count
                included_count += 1
                
        logger.info(f"Included {included_count} documents with total token count {total_token_count}")
        
        if not documents:
            if not standard_results:
                logger.warning(f"No valid documents found for foundation {foundation_name}: empty standard results provided")
            elif skipped_count > 0 and included_count == 0:
                logger.warning(f"No valid documents found for foundation {foundation_name}: all {skipped_count} documents were skipped due to token limits")
            else:
                logger.warning(f"No valid documents found for foundation {foundation_name}: documents may be missing content fields or have empty content")
            return None
        
        # Join documents with separators
        all_documents = separator.join(documents)
        
        return {
            "text": all_documents,
            "document_count": len(documents),
            "token_count": total_token_count,
            "included_count": included_count,
            "skipped_count": skipped_count
        }
    
    def build_compression_prompt(self, display_name, documents_text):
        """
        Build the compression prompt for a foundation.
        
        Args:
            display_name (str): Display name of the foundation
            documents_text (str): Concatenated documents text
            
        Returns:
            str: The compression prompt
        """
        return f"""Hier findest du eine Sammlung von Dokumenten, die Informationen über die Stiftung "{display_name}" enthalten:

<START DOKUMENTE>

{documents_text}

<ENDE DOKUMENTE>

---
---
---

<DEINE AUFGABE>

Extrahiere aus den gescrapten Website-Dokumenten relevante Informationen über die Stiftung "{display_name}".
Deine Aufgabe besteht darin, Informationen und Textpassagen aus den Dokumenten zu identifizieren und aus den Dokumenten zu zitieren und ggf. zusammenzufassen.
Deine Antwort besteht aus deinen Extraktionen, Zitaten und ggf. Zusammenfassungen die alle relevanten Informationen über die Stiftung enthalten.
Deine Aufgabe besteht darin, die Informationen aus den Dokumenten zu sammeln, zu identifizieren und Zitate aus den Dokumenten zu zitieren und ggf. zusammenzufassen ohne, dass relevante Informationen verloren gehen:
Die folgenden Recherche-Aspekte sind für mich von besonders hohem Interesse.
Falls Informationen über diese Aspekte nicht in den Dokumenten enthalten sind, dann lasse diesen Aspekt bitte weg.
Hier sind die Recherche-Aspekte und Schwerpunkte dieses Steckbriefs:

- **Name der Stiftung (inkl. Rechtsform)**
  Was ist der korrekte Name der Stiftung die in diesem Steckbrief beschrieben wird?

- **Zusammenfassung**
  Zusammenfassung der Stiftung, damit man sich schnell einen Überblick verschaffen kann. Circa 150-300 Worte
  Was sind die Hauptziele der Stiftung? Welche Mission verfolgt sie?

- **Satzungsgemäße Zwecke**
  Was sind die Satzungsgemäße Zwecke?

- **Thematische Schwerpunkte der Stiftung**
  Ausführliche Themen der Stiftung. Was sind die Schwerpunkte der Stiftung? Circa 100-200 Worte.

- **Verwirklichungsart (Operativ, Fördernd, Unbekannt)**
  Man unterscheidet zwei Arten der Verwirklichung:
  `Fördernde` Stiftungen vergeben ihre Mittel auf Antrag an Dritte, z.B. mildtätige Zuwendungen oder Fördermittel.
  `Operativ` arbeitet eine Stiftung nur dann, wenn sie ihren Satzungszweck regelmäßig durch Eigenprojekte erfüllt, z.B. indem sie ein Krankenhaus betreibt.
  Insbesondere größere Stiftungen sind häufig sowohl `operativ` als auch `fördernd` tätig.
  Operative Tätigkeiten vs. reine Förderstiftung

- **Anschrift**
  Stadt
  Postleitzahl
  Adresse
  Webseite
  E-Mail
  Telefonnummer
  Sonstige Kontaktinformationen

- **Historische Entwicklung der Stiftung**
  Gründungsjahr, Gründungskontext und Motivation
  Namensherkunft und symbolische Bedeutung
  Meilensteine (Satzungsänderungen, Fusionen etc.)

- **Rechtsstatus und Governance**
  Rechtsform der Stiftung
  Organisationsstruktur (Vorstand, Kuratorium, Fachbeiräte etc.)
  Mitarbeiterstruktur

- **Finanzierung und Vermögen**
  Einnahmequellen (Stiftungskapital, Erträge etc.)
  Jahresbudget (Aufteilung Verwaltung/Projektförderung)
  Vermögenswerte (Immobilien, Kunstsammlungen, Beteiligungen)
  Gemeinnützigkeitsstatus

- **Projekte und Programme**
  Abgeschlossene und aktive Projekte (Beschreibung, Laufzeit, Finanzvolumen)
  Leuchtturmprojekte (Beschreibung, Laufzeit, Finanzvolumen)
  Begünstigte bzw. Zielgruppen
  Kooperationspartner (Unternehmen, Kommunen, NGOs)

- **Publikationen und Wissenstransfer**
  Jahresberichte, Fachzeitschriften, Policy-Papiere etc.

- **Mitgliedschaften und Netzwerke**
  Verbandsmitgliedschaften, regionale Netzwerke, internationale Partnerschaften

- **Zertifizierungen und Auszeichnungen**
  Gütesiegel, Transparenzpreise, Spendenzertifikate, weitere Preise

- **Aktuelle Schwerpunkte und Strategie**
  Innovationsbereiche und Zukunftsprogramme

- **Kontroversen und Kritik**
  Öffentliche Debatten, interne Herausforderungen etc.

- **Ansprechpartner und Antragsmöglichkeiten**
  Förderanträge (Verfahren, Fristen) und Kontaktpersonen

- **Zusätzliche Informationen**
  Weitere relevante Angaben zur Stiftung, die im Steckbrief noch nicht erfasst wurden

- **Quellen**
  URL und kurze Beschreibung der Quellen, die für diesen Steckbrief verwendet wurden

Bitte strukturiere deine Antwort mit diesen Hauptpunkten als Überschriften.
Wenn es zu einem der Recherche-Aspekte keine Informationen in den Dokumenten gibt, dann lasse diesen Hauptpunkt gerne weg.
Weitere Informationen, die du in den Dokumenten findest, füge bitte in den Hauptpunkt "Zusätzliche Informationen" ein.
Beginne deine Antwort mit `Steckbrief von Stiftung "[Stiftungsname (falls bekannt inkl. Rechtsform)]"`.

Wenn möglich, verwende Zitate, Textpassagen oder fasse die relevanten Informationen aus den bereitgestellten Dokumenten in prägnanter Form zusammen.
Priorisiere Vollständigkeit. Deine Antwort kann gerne ausführlich sein.
Achte darauf, alle wesentlichen Details zu berücksichtigen und vermeide es, irrelevante Informationen einzufügen."""
    
    def validate_compressed_content(self, compressed_content):
        """
        Validate the compressed content to ensure it contains meaningful information.
        
        Args:
            compressed_content (str): The compressed content to validate
            
        Returns:
            bool: True if valid, False otherwise
        """
        # Check if content is None or empty
        if not compressed_content:
            logger.error("Compressed content is None or empty")
            return False
            
        # Check if the content meets the minimum length requirement (500 characters)
        if len(compressed_content.strip()) < 500:
            logger.error(f"Compressed content too short: {len(compressed_content.strip())} characters (minimum 500 required)")
            return False
            
        # Log successful validation
        logger.info(f"Compressed content validation successful with {len(compressed_content)} characters")
        return True
