# helpers.py
import re
import markdown
from markupsafe import Markup
from bs4 import BeautifulSoup


def convert_markdown_to_html(markdown_text):
    """
    Convert markdown text to HTML with added styling for SOAP sections
    """
    # Convert markdown to HTML
    html = markdown.markdown(
        markdown_text,
        extensions=[
            'markdown.extensions.extra',
            'markdown.extensions.nl2br',
            'markdown.extensions.sane_lists',
            'markdown.extensions.codehilite'
        ]
    )

    # Use BeautifulSoup to enhance the HTML with specific styling
    soup = BeautifulSoup(html, 'templates.parser')

    # Step 1: First collect all h2 elements and their styling information
    h2_elements = []
    for h2 in soup.find_all('h2'):
        if any(section in h2.text.lower() for section in ['subjective', 'objective', 'assessment', 'plan', 'personal']):
            section_text = h2.text.lower()

            # Determine section type
            section_type = None
            icon_text = ''

            if 'subjective' in section_text:
                section_type = 'subjective'
                icon_text = '👤'
            elif 'objective' in section_text:
                section_type = 'objective'
                icon_text = '🔍'
            elif 'assessment' in section_text:
                section_type = 'assessment'
                icon_text = '📋'
            elif 'plan' in section_text:
                section_type = 'plan'
                icon_text = '📅'
            elif 'personal' in section_text:
                section_type = 'personal'
                icon_text = '💬'

            h2_elements.append({
                'element': h2,
                'section_type': section_type,
                'icon_text': icon_text
            })

    # Step 2: Process each h2 element and create section divs
    for h2_info in h2_elements:
        h2 = h2_info['element']
        section_type = h2_info['section_type']
        icon_text = h2_info['icon_text']

        # Create a new div for the section
        section_div = soup.new_tag('div')
        section_div['class'] = ['soap-section', 'mb-4', 'p-3', 'border', 'rounded']

        # Add section-specific styling
        if section_type == 'subjective':
            section_div['class'] += ['subjective-section', 'border-info']
        elif section_type == 'objective':
            section_div['class'] += ['objective-section', 'border-success']
        elif section_type == 'assessment':
            section_div['class'] += ['assessment-section', 'border-warning']
        elif section_type == 'plan':
            section_div['class'] += ['plan-section', 'border-danger']
        elif section_type == 'personal':
            section_div['class'] += ['personal-section', 'border-primary']

        # Create a new h2 with the icon
        new_h2 = soup.new_tag('h2')
        new_h2['class'] = h2.get('class', []) + ['soap-section-header']

        # Add icon span to the new h2
        icon_span = soup.new_tag('span')
        icon_span['class'] = ['soap-icon', 'me-2']
        icon_span.string = icon_text + ' '
        new_h2.append(icon_span)

        # Add the original h2 text content to the new h2
        new_h2.append(h2.text)

        # Add the new h2 to the section div
        section_div.append(new_h2)

        # Find all elements that belong to this section
        # (everything until the next h2 or end of document)
        current = h2.next_sibling
        elements_to_move = []

        while current and (not current.name or current.name != 'h2'):
            if current.name or (isinstance(current, str) and current.strip()):
                elements_to_move.append(current)
            next_elem = current.next_sibling
            current = next_elem

        # Move elements into the new section div
        for element in elements_to_move:
            if element.parent:  # Check if element has a parent
                extracted = element.extract()
                section_div.append(extracted)

        # Replace the original h2 with the new section div
        if h2.parent:  # Check if h2 has a parent
            h2.replace_with(section_div)

    # Handle lists for better display
    for ul in soup.find_all(['ul', 'ol']):
        ul['class'] = ul.get('class', []) + ['list-group']
        for li in ul.find_all('li'):
            li['class'] = li.get('class', []) + ['list-group-item']

    # Return the styled HTML
    return Markup(str(soup))


def parse_soap_result(soap_text):
    """
    Parse the SOAP analysis result to extract structured information
    """
    sections = {
        'subjective': '',
        'objective': '',
        'assessment': '',
        'plan': '',
        'personal': ''
    }

    # Basic regex parsing to extract sections
    for section in sections.keys():
        pattern = re.compile(f'## {section}', re.IGNORECASE)
        match = pattern.search(soap_text)
        if match:
            start_pos = match.start()
            # Find the next section if it exists
            next_matches = [
                re.search(f'## {s}', soap_text[start_pos + 2:], re.IGNORECASE)
                for s in sections.keys() if s != section
            ]
            next_matches = [m for m in next_matches if m is not None]

            if next_matches:
                # Get the earliest next match
                next_match = min(next_matches, key=lambda m: m.start())
                end_pos = start_pos + 2 + next_match.start()
                sections[section] = soap_text[start_pos:end_pos].strip()
            else:
                # If no next section, go to the end
                sections[section] = soap_text[start_pos:].strip()

    return sections