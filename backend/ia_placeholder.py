# DulceAI - Integración de Inteligencia Artificial
# Implementación simplificada con Ollama

import os
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
import json

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Importar dependencias de LangChain
try:
    from langchain_ollama import ChatOllama
    from langchain_core.messages import HumanMessage
    DEPENDENCIES_AVAILABLE = True
    logger.info("✅ Dependencias básicas de LangChain están disponibles")
except ImportError as e:
    logger.error(f"❌ Dependencias no disponibles: {e}")
    DEPENDENCIES_AVAILABLE = False

class DulceAIIntegration:
    """
    Clase principal para la integración de IA en DulceAI
    Implementa integración básica con Ollama
    """
    
    def __init__(self):
        self.llm = None
        self.is_initialized = False
        self.error_status = None
        
        # Configuración básica
        self.config = {
            "model_name": "gemma2:2b",  # Modelo instalado en Ollama
            "temperature": 0.7,
            "max_tokens": 1000,
            "ollama_base_url": "http://localhost:11434"
        }
        
        logger.info("🍰 DulceAI IA Integration inicializada")
    
    def initialize(self):
        """
        Inicializar componentes básicos de IA con Ollama
        """
        if not DEPENDENCIES_AVAILABLE:
            logger.error("❌ Dependencias no disponibles")
            return False
            
        try:
            logger.info("🚀 Inicializando sistema de IA con Ollama...")
            
            # Inicializar Ollama con modelo gemma2:2b
            logger.info(f"📡 Conectando con Ollama ({self.config['model_name']})...")
            self.llm = ChatOllama(
                model=self.config["model_name"],
                base_url=self.config["ollama_base_url"],
                temperature=self.config["temperature"]
            )
            
            # Verificar conexión con Ollama
            try:
                test_messages = [HumanMessage(content="Hola")]
                test_response = self.llm.invoke(test_messages)
                logger.info("✅ Conexión con Ollama establecida")
                logger.info(f"📝 Respuesta de prueba: {test_response.content}")
            except Exception as e:
                logger.error(f"❌ Error conectando con Ollama: {e}")
                self.error_status = f"OLLAMA_CONNECTION_ERROR: {str(e)}"
                return False
            
            self.is_initialized = True
            logger.info("✅ Sistema de IA inicializado completamente")
            logger.info("🤖 Modelo gemma2:2b activo y funcionando")
            return True
            
        except Exception as e:
            logger.error(f"❌ Error inicializando sistema de IA: {str(e)}")
            self.error_status = f"INIT_ERROR: {str(e)}"
            return False
    
    def process_message(self, message: str, user_id: str = None) -> str:
        """
        Procesar mensaje del usuario usando Ollama o respuestas predefinidas
        """
        # Si la IA no está inicializada, usar respuestas predefinidas
        if not self.is_initialized:
            logger.info(f"📝 Usando respuestas predefinidas para: {message[:50]}...")
            return self._get_predefined_response(message)
        
        try:
            # Crear prompt especializado para pastelería
            system_prompt = """Eres DulceAI, el asistente virtual especializado de nuestra pastelería artesanal.

INSTRUCCIONES:
- Responde de manera amigable, profesional y útil
- Especialízate en productos de pastelería, tortas, cupcakes, galletas, etc.
- Si no tienes información específica, sé honesto al respecto
- Mantén un tono cálido y apasionado por la pastelería
- Responde en español
"""
            
            logger.info(f"🤖 Procesando mensaje con Ollama: {message[:50]}...")
            messages = [
                HumanMessage(content=system_prompt),
                HumanMessage(content=message)
            ]
            response = self.llm.invoke(messages)
            
            logger.info(f"✅ Respuesta generada: {response.content[:100]}...")
            return response.content.strip()
            
        except Exception as e:
            logger.error(f"❌ Error procesando mensaje: {str(e)}")
            return self._get_predefined_response(message)
    
    def _get_predefined_response(self, message: str) -> str:
        """
        Respuestas predefinidas cuando la IA no está disponible
        """
        message_lower = message.lower()
        import random
        
        # Respuestas específicas por keyword
        responses = {
            "hola": "¡Hola! 😊 Soy el asistente virtual de DulceAI. ¿En qué puedo ayudarte?",
            "precio": "Los precios varían según el producto. Puedes revisar nuestra sección de productos para ver todos los precios.",
            "pastel": "¡Excelente elección! 🎂 Tenemos una gran variedad de pasteles. ¿Te gustaría conocer nuestros productos más populares?",
            "cupcake": "¡Los cupcakes son una de nuestras especialidades! 🧁 Tenemos diferentes sabores y decoraciones.",
            "galleta": "Nuestras galletas artesanales son deliciosas! 🍪 Están hechas con ingredientes naturales.",
            "cheesecake": "¡El cheesecake de fresa es uno de nuestros productos estrella! 🍰 Está hecho con ingredientes frescos.",
            "pedido": "¡Perfecto! Para hacer un pedido, puedes agregar los productos que te gusten al carrito.",
            "entrega": "Ofrecemos servicio de entrega a domicilio. Los tiempos y costos varían según la ubicación.",
            "horario": "Nuestro horario de atención es de lunes a sábado de 8:00 AM a 8:00 PM.",
            "contacto": "Puedes contactarnos por teléfono al +57 300 123 4567 o por email a info@dulceai.com.",
            "gracias": "¡De nada! 😊 Fue un placer ayudarte. ¿Hay algo más en lo que pueda asistirte?",
            "adios": "¡Hasta luego! 👋 Espero verte pronto disfrutando de nuestros deliciosos productos."
        }
        
        # Buscar respuesta apropiada
        for keyword, response in responses.items():
            if keyword in message_lower:
                return response
        
        # Respuestas por defecto
        default_responses = [
            "Interesante pregunta. Déjame ayudarte con eso. ¿Podrías ser más específico?",
            "Entiendo tu consulta. Puedo ayudarte con información sobre nuestros productos y servicios.",
            "¡Excelente pregunta! Me gustaría ayudarte mejor. ¿Podrías contarme más detalles?",
            "Comprendo tu interés. Para darte la mejor respuesta, ¿podrías ser más específico?",
            "¡Me encanta ayudarte! Estoy aquí para responder tus preguntas sobre DulceAI."
        ]
        
        return random.choice(default_responses)
    
    def get_status(self) -> Dict[str, Any]:
        """
        Obtener estado del sistema de IA
        """
        return {
            "initialized": self.is_initialized,
            "model_name": self.config["model_name"],
            "ollama_url": self.config["ollama_base_url"],
            "error_status": self.error_status,
            "dependencies_available": DEPENDENCIES_AVAILABLE,
            "timestamp": datetime.now().isoformat()
        }

# Instancia global del sistema de IA
ai_system = DulceAIIntegration()

def initialize_ai_system() -> bool:
    """
    Inicializar el sistema de IA global
    """
    return ai_system.initialize()

def process_chat_message(message: str, user_id: str = None) -> str:
    """
    Procesar mensaje de chat usando el sistema de IA
    """
    return ai_system.process_message(message, user_id)

def get_ai_status() -> Dict[str, Any]:
    """
    Obtener estado del sistema de IA
    """
    return ai_system.get_status()