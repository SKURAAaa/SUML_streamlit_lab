import streamlit as st
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM

st.set_page_config(page_title="Aplikacja NLP", page_icon="🌍")
st.success('Gratulacje! Z powodzeniem uruchomiłeś aplikację')

st.title('🌍 Aplikacja NLP: Analiza i Tłumaczenie')
st.image("https://images.unsplash.com/photo-1451226428352-cf66bf8a0317?q=80&w=800",
         caption="Przetwarzanie Języka Naturalnego (NLP)")

# instrukcja
st.info(
    '**Instrukcja:** Wybierz z menu opcję, wpisz tekst po angielsku i naciśnij odpowiedni przycisk, aby aplikacja przetworzyła dane. Narzędzie pozwala na ocenę sentymentu oraz tłumaczenie na język niemiecki.')

st.header('Przetwarzanie języka naturalnego')

option = st.selectbox(
    "Wybierz opcję z menu:",
    [
        "Wydźwięk emocjonalny tekstu (eng)",
        "Tłumaczenie tekstu (ENG -> GER)",
    ],
)

if option == "Wydźwięk emocjonalny tekstu (eng)":
    text = st.text_area(label="Wpisz tekst po angielsku:")

    #Przycisk
    if st.button("Oceń wydźwięk"):
        if text:
            with st.spinner(text='Analizuję wydźwięk emocjonalny...'):
                try:
                    classifier = pipeline("sentiment-analysis")
                    answer = classifier(text)
                    st.success('Analiza zakończona sukcesem!')
                    st.write(answer)
                except Exception as e:
                    st.error(f"Wystąpił błąd podczas analizy: {e}")
        else:
            st.warning("Najpierw wpisz tekst do analizy!")

elif option == "Tłumaczenie tekstu (ENG -> GER)":
    text = st.text_area(label="Wpisz tekst po angielsku do przetłumaczenia:")

    # Przycisk
    if st.button("Przetłumacz"):
        if text:
            with st.spinner(text='Trwa tłumaczenie... '):
                try:
                    #model i tokenizator
                    model_name = "Helsinki-NLP/opus-mt-en-de"
                    tokenizer = AutoTokenizer.from_pretrained(model_name)
                    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

                    inputs = tokenizer(text, return_tensors="pt")
                    outputs = model.generate(**inputs)
                    translated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

                    st.success('Tłumaczenie zakończone sukcesem!')
                    st.write("**Przetłumaczony tekst:**")
                    st.info(translated_text)
                except Exception as e:
                    st.error(f"Wystąpił błąd podczas tłumaczenia: {e}")
                    st.info(
                        "💡 Wskazówka: Jeśli w błędzie pojawia się informacja o brakujących bibliotekach, wpisz w terminalu: pip install sentencepiece sacremoses torch")
        else:
            st.warning("Najpierw wpisz tekst do przetłumaczenia!")

st.markdown("---")
st.subheader("Numer indeksu: S25972")