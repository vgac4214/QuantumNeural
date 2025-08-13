import uuid
import json
import pandas as pd
import io
import base64
import streamlit as st
import os
from datetime import datetime

def generate_simulation_id():
    """
    Generate a unique identifier for a simulation.
    
    Returns:
    --------
    str
        Unique simulation identifier
    """
    return str(uuid.uuid4())

def export_data(metrics, format_type, filename):
    """
    Export simulation metrics data in the specified format.
    
    Parameters:
    -----------
    metrics : list of dict
        List of dictionaries containing metrics data
    format_type : str
        Format to export data in ('CSV', 'JSON', or 'Excel')
    filename : str
        Name of the file to export
        
    Returns:
    --------
    None
    """
    if not metrics:
        st.error("No data to export")
        return
    
    # Convert metrics to DataFrame
    df = pd.DataFrame(metrics)
    
    # Create download link based on format
    if format_type == "CSV":
        csv = df.to_csv(index=False)
        b64 = base64.b64encode(csv.encode()).decode()
        href = f'<a href="data:file/csv;base64,{b64}" download="{filename}">Download {filename}</a>'
    elif format_type == "JSON":
        json_str = df.to_json(orient="records")
        b64 = base64.b64encode(json_str.encode()).decode()
        href = f'<a href="data:file/json;base64,{b64}" download="{filename}">Download {filename}</a>'
    elif format_type == "Excel":
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
            df.to_excel(writer, sheet_name="Metrics", index=False)
        b64 = base64.b64encode(output.getvalue()).decode()
        href = f'<a href="data:application/vnd.openxmlformats-officedocument.spreadsheetml.sheet;base64,{b64}" download="{filename}">Download {filename}</a>'
    
    st.markdown(href, unsafe_allow_html=True)

def format_timestamp(timestamp_str):
    """
    Format a timestamp string for display.
    
    Parameters:
    -----------
    timestamp_str : str
        ISO format timestamp string
        
    Returns:
    --------
    str
        Formatted timestamp string
    """
    try:
        dt = datetime.fromisoformat(timestamp_str)
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except (ValueError, TypeError):
        return timestamp_str

def parse_database_url():
    """
    Parse the DATABASE_URL environment variable into connection parameters.
    
    Returns:
    --------
    dict
        Dictionary containing database connection parameters
    """
    db_url = os.getenv("DATABASE_URL", "")
    
    if not db_url:
        return {
            "host": os.getenv("PGHOST", "localhost"),
            "database": os.getenv("PGDATABASE", "postgres"),
            "user": os.getenv("PGUSER", "postgres"),
            "password": os.getenv("PGPASSWORD", ""),
            "port": os.getenv("PGPORT", "5432")
        }
    
    # Parse the URL format: postgresql://user:password@host:port/database
    try:
        if "://" in db_url:
            _, credentials_and_path = db_url.split("://")
            user_pass, host_port_db = credentials_and_path.split("@")
            
            if ":" in user_pass:
                user, password = user_pass.split(":")
            else:
                user, password = user_pass, ""
                
            if "/" in host_port_db:
                host_port, database = host_port_db.split("/")
                if ":" in host_port:
                    host, port = host_port.split(":")
                else:
                    host, port = host_port, "5432"
            else:
                host, port = host_port_db, "5432"
                database = ""
                
            return {
                "host": host,
                "database": database,
                "user": user,
                "password": password,
                "port": port
            }
    except Exception as e:
        print(f"Error parsing DATABASE_URL: {e}")
    
    # Return default values if parsing fails
    return {
        "host": "localhost",
        "database": "postgres",
        "user": "postgres",
        "password": "",
        "port": "5432"
    }
