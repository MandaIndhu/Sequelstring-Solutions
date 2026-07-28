CREATE TABLE documents (
    document_id NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_name VARCHAR2(255) NOT NULL,
    file_path VARCHAR2(500),
    upload_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    total_pages NUMBER DEFAULT 0,
    total_chunks NUMBER DEFAULT 0,
    processing_status VARCHAR2(50) DEFAULT 'PROCESSING',
    category VARCHAR2(100) DEFAULT 'Not Classified'
);


CREATE TABLE document_chunks (
    chunk_id NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    document_id NUMBER NOT NULL,

    page_number NUMBER NOT NULL,

    chunk_text CLOB NOT NULL,

    embedding CLOB,

    CONSTRAINT fk_chunk_document
        FOREIGN KEY (document_id)
        REFERENCES documents(document_id)
        ON DELETE CASCADE
);


CREATE TABLE conversations (
    conversation_id NUMBER
        GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    session_id VARCHAR2(100) NOT NULL,

    question CLOB NOT NULL,

    answer CLOB NOT NULL,

    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);


CREATE TABLE analytics (
    analytics_id NUMBER
        GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    document_id NUMBER,

    action VARCHAR2(50),

    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT fk_analytics_document
        FOREIGN KEY (document_id)
        REFERENCES documents(document_id)
        ON DELETE SET NULL
);


CREATE INDEX idx_chunks_document
ON document_chunks(document_id);


CREATE INDEX idx_conversation_session
ON conversations(session_id);

COMMIT;